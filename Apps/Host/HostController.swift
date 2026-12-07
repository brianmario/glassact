import AppKit
import ApplicationServices
import CoreMedia
import CoreVideo
import Darwin
import IOKit.pwr_mgt
import ScreenCaptureKit
import GlassActCodec
import GlassActCore
import GlassActHybridVideo
import GlassActShare
import GlassActTransport
import GlassActWire
import os

/// Transfer box for framework objects (SCContentFilter, SCWindow, AXUIElement…)
/// that are immutable-in-practice but not marked Sendable, so explicit queue
/// hops compile under Swift 6 strict concurrency.
struct UnsafeSendableBox<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}

/// Wires capture (`ScreenCapture`) → HostEngine → QUICServer, plus the §7
/// recorder flag.
///
/// Concurrency (§8): queue-confined, not actor-isolated. State is confined to
/// the main thread or `encodeQueue` as documented per property; hops are explicit `DispatchQueue.async`. `@unchecked Sendable`
/// so those hops (and SCK/Network callbacks) compile under Swift 6 strict
/// concurrency without introducing actors into the pixel path.
final class HostController: NSObject, SCContentSharingPickerObserver,
                            @unchecked Sendable {
    static let controlPort: UInt16 = 4433

    /// Pinned full-screen video is simply how the host works.
    /// GLASSACT_TILE_ONLY=1 is a debug-only escape hatch for A/B measuring
    /// against the tile path — not a user-facing mode: no encoder factory,
    /// so no video caps are offered and the session is tiles only.
    static var videoEnabled: Bool {
        ProcessInfo.processInfo.environment["GLASSACT_TILE_ONLY"] == nil
    }

    /// The Host's AV1 encoder (§4.6): Glass Act's own (`HybridRegionEncoder`), on Apple silicon;
    /// elsewhere HEVC only. To switch back to libaom's (`AOMRegionEncoder`,
    /// kept in the package), make this `.libaom`.
    static let av1Encoder: HostVideoEncoders.AV1 = .glassAct

    var onStatus: (String) -> Void = { _ in }

    /// What the menu bar shows: a summary of the session, not the log.
    enum Phase: Equatable {
        case starting, needsScreenRecording, listening, viewerConnected, stopped
    }
    /// Main thread; fires on change only.
    var onPhase: (Phase) -> Void = { _ in }
    /// Main thread.
    private(set) var phase: Phase = .starting {
        didSet { if phase != oldValue { onPhase(phase) } }
    }
    /// Main thread: a permission this session needs is missing (input
    /// without Accessibility, capture revoked) — the app shows setup.
    var onPermissionProblem: () -> Void = {}
    /// Main thread: when the current viewer's transport came up.
    private(set) var viewerConnectedAt: Date?
    private(set) var fingerprint = ""
    /// Main thread: capture is running. It runs only while something needs frames — a
    /// viewer's session, or a trace being recorded — not merely because the Host is.
    private(set) var isRunning = false
    /// Main thread: viewers can connect. The listener runs from launch (once the identity
    /// and Screen Recording are there) until the Host quits; quitting is how the person
    /// at the Mac stops sharing.
    private(set) var isListening = false
    private(set) var isRecording = false

    private let encodeQueue = DispatchQueue(label: "glassact.host.encode", qos: .userInteractive)
    private let slot = LatestFrameSlot()
    /// Main thread. Capture and its recovery (§4.1); frames land in `slot`
    /// and are drained on `encodeQueue`.
    private lazy var capture: ScreenCapture<ScreenCaptureKitBackend> = {
        let capture = ScreenCapture(backend: ScreenCaptureKitBackend(), frames: slot, onFrame: { [weak self] in
            self?.encodeQueue.async { [weak self] in self?.drain() }
        })
        capture.onStatus = { [weak self] in self?.onStatus($0) }
        capture.onEvent = { [weak self] in self?.captureEvent($0) }
        capture.onCapturingChanged = { [weak self] capturing in
            guard let self else { return }
            self.lockStateLock.withLock {
                self.syncedCaptureActive = capturing
                self.syncedCaptureScopeGen &+= 1
            }
            if !capturing {
                self.invalidateTextFocusForScopeChange()
            } else {
                self.textFocusWatch.refreshGateNow()
            }
        }
        capture.target = { [weak self] in
            guard let self else { return .display(CGMainDisplayID()) }
            return self.singleWindowID != 0 ? .window(self.singleWindowID)
                : .display(self.virtualDisplay?.displayID ?? self.physicalDisplay)
        }
        return capture
    }()
    private var identity: SecIdentity?
    // Session lifecycle (main-thread): the server, the active transport, and
    // its tick timer are created, replaced, and torn down only on main;
    // transport callbacks hop here and are identity-checked, so a late
    // callback from a superseded transport can't touch the live session.
    private var server: QUICServer?
    private var transport: QUICTransport?
    private var tickTimer: DispatchSourceTimer?
    private var engine: HostEngine? // encodeQueue-confined
    /// Text focus geometry watcher (§4.10, TEXT_FOCUS 0x64). Immutable
    /// callbacks wired once on `main` via `makeTextFocusWatch()`.
    private lazy var textFocusWatch: TextFocusWatch = makeTextFocusWatch()
    /// encodeQueue-confined mirror of the transport the engine talks to (for
    /// in-session engine rebuilds, which run on encodeQueue).
    private var sessionTransport: QUICTransport?
    /// encodeQueue: a session whose engine waits for capture's first frame (capture starts
    /// when the viewer connects, and the engine is made at the size it delivers), whether
    /// that session's transport is up already (its HELLO goes as the engine is made), and
    /// since when it waits.
    private var engineAwaitsFrame: QUICTransport?
    private var engineStartPending = false
    private var engineAwaitedSinceUS: UInt64 = 0
    /// encodeQueue: capture has started and not been stopped since. A stopped stream can
    /// still deliver a frame or two; without this they'd set `frameWidth`, and the next
    /// session's engine could be made at a size its own capture doesn't deliver.
    private var acceptsFrames = false
    /// Main thread: stopping capture after a session ended (`scheduleCaptureStop`).
    private var pendingCaptureStop: DispatchWorkItem?
    /// Main thread: the display the person chose to share (Choose Display…), used when the
    /// next session starts capture; nil: the main display.
    private var preferredFilter: SCContentFilter?
    /// Main thread: the session now ending was ended here (Disconnect Viewer, or the
    /// system's own screen-sharing control): someone is at the Mac, so no lock after it.
    private var endedHere = false
    private var pixelScale: CGFloat = 1
    private var contentOrigin: CGPoint = .zero
    /// main-thread: the physical display a full-display capture shows, set
    /// when capture starts on it (0: not known yet). Geometry follows this
    /// display, not whichever one is main: someone at the Mac can make
    /// another display main mid-share.
    private var sharedDisplayID: CGDirectDisplayID = 0 {
        didSet {
            let changed = sharedDisplayID != oldValue
            lockStateLock.withLock {
                syncedSharedDisplayID = sharedDisplayID
                if changed { syncedCaptureScopeGen &+= 1 }
            }
            if changed { invalidateTextFocusForScopeChange() }
        }
    }
    /// The viewer's last "Scale" request, to re-fit the capture when the
    /// display changes shape under it (main-thread).
    private var lastScaleRequest: (widthPoints: Int, heightPoints: Int, scale: Int)?
    private var displayReconcilePending = false
    /// Display choice (§4.10), main thread: this session's viewer asked for the display list, so
    /// it gets it again when displays change; and a switch is being made (one at a time).
    private var viewerWantsDisplayList = false
    private var displaySwitchInProgress = false
    /// encodeQueue: the answer to the last pick and a fresh list, sent once the rebuilt
    /// session runs (sent before its re-HELLO is answered, the new engine would drop them).
    private var pendingDisplaySelected: WireDisplaySelection?
    private var pendingDisplayListAfterSwitch = false
    // RESIZE support (§3.5): the viewer picks a
    // geometry policy — "Client Resolution" switches the HOST DISPLAY
    // (personal/unattended hosts), "Scale" downsamples the capture.
    private var lastFilter: SCContentFilter?
    private var captureWidth = 0
    private var captureHeight = 0
    private var originalDisplayMode: CGDisplayMode?
    /// The mode (points) the host switched the display to for a viewer, if
    /// any — checked before a HELLO claims the geometry is final.
    private var appliedDisplaySize: (width: Int, height: Int)?
    /// The mode behind `appliedDisplaySize`, for re-applying it (main-thread).
    private var appliedDisplayMode: CGDisplayMode?
    /// Re-applies of the viewer's mode after macOS moved the display off it
    /// (main-thread), rate-limited so the host never fights the system in a loop.
    private var displayReapplies: [Date] = []
    private var displayReapplyPending = false
    private var geometrySettled = false // one handshake geometry cycle per arm
    private var captureModified = false // display switched OR capture downscaled — restore on disconnect
    private var mouseButtonsDown = 0 // bitmask (bit 0 L, 1 R, 2 other) — drag vs move
    /// Keys this session pressed and hasn't released (encode queue).
    private var keysDown: Set<Int> = []
    /// The source of every key event the Host posts: a private one, with its
    /// own key-state table, as macOS Screen Sharing's agent posts from. The
    /// events are what a nil source gives (the keyboard type included), but
    /// the Host's keys don't mix into the session's combined state.
    private let keySource = CGEventSource(stateID: .privateState)
    /// Main-thread-only event source for `postUnlockPassword` so it never
    /// races `keySource` (which `encodeQueue` uses for live input injection).
    private let unlockKeySource = CGEventSource(stateID: .privateState)
    /// The held press's click count: a double-click-drag selects by word.
    private var heldClickState: Int64 = 1
    private var warnedNoAccessibility = false
    private var loggedFirstInject = false // one-time "input works" log line
    // Single-window mode (main-thread). The viewer drives the pick: it asks
    // for the list (windowSelect 0), the host enumerates via SCShareableContent
    // (needs Screen Recording), the viewer picks (windowSelect id), and the host
    // swaps its capture filter to that one window — the pinned-video path is
    // unchanged. `savedDisplayFilter` restores full-display on endSession.
    private var enumeratedWindows: [SCWindow] = []
    private var savedDisplayFilter: SCContentFilter?
    private var singleWindowID: UInt32 = 0 { // 0 = full display
        didSet {
            let changed = singleWindowID != oldValue
            lockStateLock.withLock {
                syncedSingleWindowID = singleWindowID
                if changed { syncedCaptureScopeGen &+= 1 }
            }
            if changed { invalidateTextFocusForScopeChange() }
        }
    }
    // The shared window's AX element + its original frame, snapshotted at pick
    // BEFORE any resize, so we drive it reliably and restore it on disconnect
    // (like the display-resolution restore). Frame-matching a stale
    // SCWindow.frame after resizes would misfire, hence the cached element.
    private var sharedAXWindow: AXUIElement? {
        didSet {
            if sharedAXWindow == nil {
                lockStateLock.withLock { syncedSharedAXWindow = nil }
            }
        }
    }
    private var originalWindowFrame: CGRect?
    // Clipboard sync
    private var clipboardTimer: Timer?
    private var lastClipboardHash = 0
    private var clipboardChangeCount = -1
    private var pendingDisplayRestore: DispatchWorkItem? // main-thread
    /// main-thread: the viewer asked for a virtual display at its size
    /// (geoMode 4); the physical displays mirror it while it exists.
    private var virtualDisplay: VirtualDisplay?
    /// main-thread: monotonic generation incremented on every virtual-display
    /// bring-up or teardown so stale async continuations never tear down a
    /// replacement viewer's reused virtual display.
    private var virtualDisplayRequestGen: UInt64 = 0
    /// main-thread: the physical display's capture filter, for teardown.
    private var physicalFilter: SCContentFilter?
    /// Lock-on-disconnect timer (main thread), and whether a viewer transport
    /// is up right now.
    private var pendingLock: DispatchWorkItem?
    private var viewerSessionLive = false
    /// main-thread: transport currently in its 500 ms local-disconnect close
    /// grace; `isLiveSession` rejects it immediately so no inbound control or
    /// async continuation can act on it while the close notice drains.
    private var disconnectingTransportID: ObjectIdentifier?
    /// main-thread: snapshot of agent flags taken right before ending policy on
    /// local disconnect / closed shared window, so `.cancelled` teardown still
    /// logs agent disconnect and skips Lock When Viewer Leaves for headless agents.
    private var disconnectingMeta: (id: ObjectIdentifier, isSessionAgent: Bool, agentActive: Bool, agentTag: String)?
    /// encodeQueue: most recent `VIEWER_BYE` reason keyed by transport so
    /// teardown still reads it even if `.cancelled`/`.failed` reached `main`
    /// ahead of the `VIEWER_BYE` control hop.
    private var viewerByeSlot = HostViewerByeSlot()
    /// main-thread: the screen was locked when the current run of viewer
    /// sessions began. Lock When Viewer Leaves only puts back a lock that
    /// was there: a Mac someone left unlocked stays unlocked. A reconnect
    /// within the lock grace keeps the first session's answer (the remote
    /// user has unlocked it since).
    private var lockedWhenViewerArrived = false
    // Auto-scale (airplane story, main-thread): sustained severe link
    // pressure halves the capture; once the link shows room for the full
    // capture again it comes back (`ScaleRecovery`), and native also
    // restores on disconnect (via the captureModified restore path) or stop.
    private var autoScaledDown = false
    /// The capture the rung halved, to come back to (main thread).
    private var autoScaleFull: (width: Int, height: Int, pointScale: CGFloat)?
    /// How long a halved capture waits before it may come back; doubles each
    /// time the rung comes down again after a recovery (main thread).
    private var autoScaleRecoverHoldS: UInt64 = 60
    private var autoScaleRecovered = false
    /// encodeQueue copy of the above, for engines built in-session at the
    /// halved size: (full pixel count, hold µs), nil at full size.
    private var autoScaleRecovery: (pixels: Int, holdUS: UInt64)?
    private var recordingArmed = false // encodeQueue-confined
    // Video telemetry snapshot (encodeQueue-confined): transition lines fire
    // the moment a region forms or dissolves; rates ride the 2 s heartbeat.
    private var telePrevStats = HostStats()
    private var telePrevUS: UInt64 = 0
    /// The engine `telePrevStats` came from: a new session's engine starts
    /// its counters at 0, and diffing against the old one's would print
    /// negative rates (`bw -5675 Kbps · tiles -16974`).
    private var telePrevEngine: ObjectIdentifier?
    /// Where the screen changes (SCK dirty rects), per status interval —
    /// names what keeps an "idle" session sending. encodeQueue only.
    private var changeHotspots = ChangeHotspots()
    private var recorder: ScapRawWriter?
    private var recordName = ""
    /// encodeQueue only: the raw file `recorder` writes.
    private var recordRaw: URL?
    /// Compresses finished captures, off the capture's way.
    private let traceQueue = DispatchQueue(label: "glassact.host.traces", qos: .utility)
    private var frameCount = 0 // encodeQueue-confined
    // Static-screen drain (encodeQueue-confined): SCK stops delivering frames
    // the moment the host screen goes quiet, but governor-deferred tiles,
    // post-dissolve repaints, and open batches only make progress on encode
    // ticks — without them the viewer would sit on a mixed-generation
    // mosaic until the screen next changes. Keep the last frame and
    // self-tick from it while work remains.
    private var lastFrame: CMSampleBuffer?
    private var lastCaptureUS: UInt64 = 0
    private var lastSyntheticTickUS: UInt64 = 0
    // Cursor as metadata (encodeQueue-confined except where noted)
    private var lastCursorX = Int.min
    private var lastCursorY = Int.min
    private var lastCursorVisible = false
    /// A UI tree read is running (encode queue).
    private var uiTreeBusy = false
    private var cursorMetadataActive = false // showsCursor turned off + image timer running
    private var cursorImageTimer: Timer? // main-thread
    private var lastCursorImageHash = 0 // main-thread
    private var lastCursorImageSend = Date.distantPast // main-thread
    private var framesWithRects = 0 // encodeQueue-confined
    private var supersededFrames = 0 // encodeQueue-confined: slot drops whose rects were merged
    private var viewerConnectedUS: UInt64 = 0 // encodeQueue-confined: this connection's start
    private var frameWidth = 0 // encodeQueue: size of the latest captured frame
    private var frameHeight = 0

    // MARK: - Identity (self-signed, made on first run; §13)

    func loadIdentity() throws {
        let (loaded, source) = try QUICIdentity.loadForApp(directory: Self.dataDirectory, name: "identity",
                                                           commonName: "glassact-host")
        identity = loaded
        fingerprint = try QUICIdentity.fingerprint(of: loaded)
        print("glassact-host key: \(QUICIdentity.keyString(fingerprint))")
        onStatus("identity: \(source.description)")
        onStatus("ready (port \(Self.controlPort))")
    }

    /// ~/Library/Application Support/Glass Act (see AppPaths).
    static var dataDirectory: URL { AppPaths.dataDirectory }

    // MARK: - Viewer authorization (mutual TLS)

    /// Viewer certificate fingerprints the user approved. The listener
    /// requires a client certificate and admits only these — an unapproved
    /// viewer is refused during the TLS handshake, before it sees a pixel or
    /// can inject input.
    let authorizedViewers = AuthorizedViewers(
        url: HostController.dataDirectory.appendingPathComponent(IdentityFiles.approvedViewers))
    /// What agents may do here, and the record of what they did.
    let agentAccess = AgentAccess()
    let agentAudit = AgentAudit(directory: HostController.dataDirectory)
    /// Main: the approved-viewers list changed (its window follows).
    var onApprovalsChanged: (() -> Void)?

    private func approvalsChanged() {
        DispatchQueue.main.async { [weak self] in self?.onApprovalsChanged?() }
    }
    private var approvalsPending: Set<String> = [] // main-thread
    private var deniedThisRun: Set<String> = []   // main-thread
    /// One prompt at a time, quiet after a denial (§13). Main thread.
    private var promptGate = ApprovalPromptGate()

    /// Listener queue (TLS verify block): must answer immediately. Unknown
    /// keys are refused now. Under "Ask Me" (and always for agents, unless
    /// new viewers are closed) the user is asked, and approval takes effect
    /// on the viewer's automatic redial. Under "Sign In" a viewer is refused
    /// without a dialog: it signs in with this Mac's account instead (§13).
    private func authorize(peer: QUICTransport.PeerCertificate) -> Bool {
        if authorizedViewers.contains(peer.fingerprint) { return true }
        let policy = newViewerPolicy
        if policy == .ask || (peer.isAgent && policy != .closed) {
            DispatchQueue.main.async { [weak self] in self?.requestApproval(peer) }
        }
        return false
    }

    // MARK: - New viewers: sign in with this Mac's account

    static let newViewerPolicyKey = "glassact.host.newViewers"

    /// Any thread. What happens to a viewer key this Mac hasn't approved.
    var newViewerPolicy: NewViewerPolicy {
        get {
            UserDefaults.standard.string(forKey: Self.newViewerPolicyKey)
                .flatMap(NewViewerPolicy.init(rawValue:)) ?? .signIn
        }
        set {
            UserDefaults.standard.set(newValue.rawValue, forKey: Self.newViewerPolicyKey)
            onStatus("new viewers: \(newValue.rawValue)")
        }
    }

    /// Wrong passwords since launch, for the menu (main thread).
    private(set) var failedSignIns = 0
    private(set) var lastFailedSignInAddress = ""

    private lazy var signInGate = SignInGate(
        verifier: LocalAccountVerifier(),
        policy: { [weak self] in self?.newViewerPolicy ?? .closed },
        isApproved: { [weak self] fingerprint in self?.authorizedViewers.contains(fingerprint) ?? false },
        approve: { [weak self] approval in self?.approveSignedIn(approval) ?? false },
        onEvent: { [weak self] event in
            DispatchQueue.main.async { self?.signInEvent(event) }
        })

    /// The sign-in gate's queue. The key that signed in becomes an approved
    /// viewer with full control, like Allow in the dialog.
    private func approveSignedIn(_ approval: SignInGate.Approval) -> Bool {
        do {
            try authorizedViewers.add(approval.fingerprint, viewOnly: false, kind: .viewer)
            authorizedViewers.noteDevice(approval.fingerprint, device: approval.device)
            approvalsChanged()
            return true
        } catch {
            onStatus("couldn't save a signed-in viewer: \(error.localizedDescription)")
            return false
        }
    }

    /// Main thread.
    private func signInEvent(_ event: SignInGate.Event) {
        switch event {
        case let .signedIn(approval):
            let who = approval.device.isEmpty ? "A new viewer" : "“\(approval.device)”"
            onStatus("viewer \(QUICIdentity.abbreviatedKeyString(approval.fingerprint)) signed in from \(approval.address)")
            HostNotifications.post(title: "New viewer signed in",
                                   body: "\(who) can now connect to this Mac. Forget it in Approved Viewers if that wasn’t you.")
        case let .wrongPassword(address):
            failedSignIns += 1
            lastFailedSignInAddress = address
            onStatus("wrong password from \(address) (\(failedSignIns) since launch)")
        case let .throttled(seconds):
            onStatus("viewer sign-in paused for \(seconds / 60 + 1) min after repeated wrong passwords")
            HostNotifications.post(title: "Viewer sign-in paused",
                                   body: "Someone entered the wrong password \(SignInThrottle.maxFailuresPerWindow) times. "
                                       + "Sign-in resumes in \(seconds / 60 + 1) minutes.")
        }
    }


    /// Main thread.
    private func requestApproval(_ peer: QUICTransport.PeerCertificate) {
        let fingerprint = peer.fingerprint
        guard isListening, !approvalsPending.contains(fingerprint),
              !deniedThisRun.contains(fingerprint), !authorizedViewers.contains(fingerprint) else { return }
        // A prompt is up, or one was just denied: this key is refused like
        // any other for now, and its dialer's next retry asks again.
        guard promptGate.begin(now: ProcessInfo.processInfo.systemUptime) else { return }
        approvalsPending.insert(fingerprint)
        defer { approvalsPending.remove(fingerprint) }
        let code = QUICIdentity.verificationCode(hostFingerprint: self.fingerprint,
                                                 viewerFingerprint: fingerprint)
        let who = peer.isAgent ? "agent" : "viewer"
        onStatus("\(who) \(QUICIdentity.abbreviatedKeyString(fingerprint)) is asking to connect (code \(code))")
        let decision = MainActor.assumeIsolated {
            ApprovalAlert.run(code: code, viewerFingerprint: fingerprint, isAgent: peer.isAgent)
        }
        promptGate.end(allowed: decision != .deny, now: ProcessInfo.processInfo.systemUptime)
        guard decision != .deny else {
            deniedThisRun.insert(fingerprint)
            onStatus("\(who) \(QUICIdentity.abbreviatedKeyString(fingerprint)) denied")
            if peer.isAgent { agentAudit.log("approval denied for agent key \(QUICIdentity.abbreviatedKeyString(fingerprint))") }
            return
        }
        do {
            try authorizedViewers.add(fingerprint, viewOnly: decision == .viewOnly,
                                      kind: peer.isAgent ? .agent : .viewer)
            onStatus("\(who) \(QUICIdentity.abbreviatedKeyString(fingerprint)) approved\(decision == .viewOnly ? " (view only)" : "") "
                     + "— connecting on its next retry")
            if peer.isAgent {
                agentAudit.log("approved agent key \(QUICIdentity.abbreviatedKeyString(fingerprint)) for \(decision == .viewOnly ? "viewing only" : "control")")
            }
            approvalsChanged()
        } catch {
            onStatus("couldn't save the approval: \(error.localizedDescription)")
        }
    }

    /// Main thread: `t` is the live viewer session's transport (and not
    /// currently in its local disconnect grace).
    func isLiveSession(_ t: QUICTransport?) -> Bool {
        guard let t else { return false }
        return viewerSessionLive && transport === t && disconnectingTransportID != ObjectIdentifier(t)
    }

    /// The key of the viewer connected right now, if any (main thread).
    var connectedViewerFingerprint: String? {
        viewerSessionLive ? transport?.peerCertificate?.fingerprint : nil
    }

    /// Main thread. Revokes one approval; if that key is connected (or
    /// currently establishing), its session ends immediately.
    func forgetViewer(_ fingerprint: String) {
        let entry = authorizedViewers.entry(for: fingerprint)
        do {
            guard try authorizedViewers.remove(fingerprint) else { return }
        } catch {
            onStatus("couldn't forget that viewer: \(error.localizedDescription)")
            return
        }
        deniedThisRun.remove(fingerprint)
        let isAgent = entry?.isAgent == true
        let what = isAgent ? "agent" : "viewer"
        if isAgent { agentAudit.log("forgot agent key \(QUICIdentity.abbreviatedKeyString(fingerprint))") }
        if let active = transport, active.peerCertificate?.fingerprint == fingerprint {
            disconnectViewer(status: "forgetting the connected \(what)")
            onStatus("\(what) \(QUICIdentity.abbreviatedKeyString(fingerprint)) forgotten and disconnected")
        } else {
            onStatus("\(what) \(QUICIdentity.abbreviatedKeyString(fingerprint)) forgotten")
        }
        approvalsChanged()
    }

    /// Main thread. The user's own name for an approved key ("" = default).
    func renameViewer(_ fingerprint: String, to name: String) {
        do {
            try authorizedViewers.rename(fingerprint, to: name)
        } catch {
            onStatus("couldn't rename: \(error.localizedDescription)")
        }
        approvalsChanged()
    }

    /// Main thread. Switch an approved key between control and view only;
    /// a connected one changes at once (an agent hears AGENT_SCOPE).
    func setViewerViewOnly(_ fingerprint: String, _ viewOnly: Bool) {
        do {
            try authorizedViewers.setViewOnly(fingerprint, viewOnly)
        } catch {
            onStatus("couldn't change access: \(error.localizedDescription)")
            return
        }
        agentAudit.log("key \(QUICIdentity.abbreviatedKeyString(fingerprint)) set to \(viewOnly ? "view only" : "control") at this Mac")
        if let active = transport, active.peerCertificate?.fingerprint == fingerprint {
            agentAccess.setViewOnly(viewOnly, for: ObjectIdentifier(active))
            if viewOnly {
                viewerWantsDisplayList = false
                encodeQueue.async { [weak self, weak active] in
                    guard let self, self.sessionTransport === active else { return }
                    self.releaseHeldInput()
                }
            }
            let allowUnlock = canRemoteUnlock(peer: active.peerCertificate)
            encodeQueue.async { [weak self, weak active] in
                guard let self,
                      let live = HostControlDelivery.engine(current: self.engine,
                                                            sessionTransport: self.sessionTransport,
                                                            deliveredBy: active) else { return }
                let wasAvailable = live.unlockAvailable
                live.unlockAvailable = allowUnlock
                if !wasAvailable && allowUnlock && live.isRunning {
                    live.sendUnlockState(UnlockState.available)
                }
            }
            if !allowUnlock { cancelPendingUnlock(replyState: UnlockState.failed) }
            textFocusWatch.refreshGateNow()
        }
        approvalsChanged()
    }

    /// Main thread. Confirms a pre-upgrade legacy viewer (`approvedAs == .unknown`)
    /// as a human viewer (`approvedAs = .viewer`) so it qualifies for remote unlock.
    func confirmViewerForUnlock(_ fingerprint: String) {
        do {
            guard try authorizedViewers.confirmAsViewer(fingerprint) else { return }
        } catch {
            onStatus("couldn't confirm viewer for unlock: \(error.localizedDescription)")
            return
        }
        onStatus("viewer \(QUICIdentity.abbreviatedKeyString(fingerprint)) confirmed for remote unlock")
        if let active = transport, active.peerCertificate?.fingerprint == fingerprint {
            let allowUnlock = canRemoteUnlock(peer: active.peerCertificate)
            encodeQueue.async { [weak self, weak active] in
                guard let self,
                      let live = HostControlDelivery.engine(current: self.engine,
                                                            sessionTransport: self.sessionTransport,
                                                            deliveredBy: active) else { return }
                let wasAvailable = live.unlockAvailable
                live.unlockAvailable = allowUnlock
                if !wasAvailable && allowUnlock && live.isRunning {
                    live.sendUnlockState(UnlockState.available)
                }
            }
        }
        approvalsChanged()
    }

    /// Main thread. Revokes every approval and drops the current session.
    func forgetApprovedViewers() {
        do {
            try authorizedViewers.removeAll()
        } catch {
            onStatus("couldn't clear approvals: \(error.localizedDescription)")
            return
        }
        deniedThisRun.removeAll()
        if transport != nil { disconnectViewer(status: "forgetting the connected viewer") }
        onStatus("approved viewers forgotten")
        approvalsChanged()
    }

    // MARK: - Capture lifecycle

    /// Viewer logs sent over the session (Session › Send Logs to Host).
    private let logInbox = ViewerLogInbox(directory: AppPaths.logsDirectory.appendingPathComponent("from-viewer"))

    private var displayWatchRegistered = false
    /// Guards `sessionOffScreen`, `screenLock`, `syncedSingleWindowID`,
    /// `syncedSharedDisplayID`, `syncedVirtualDisplayID`, `syncedCaptureActive`,
    /// `syncedCaptureScopeGen`, `syncedSharedAXWindow`, `syncedLiveTransportID`,
    /// and `warnedNoAccessibility`, which are mutated on main/transport queues
    /// and read across queues.
    private let lockStateLock = NSLock()
    private var syncedSingleWindowID: UInt32 = 0
    private var syncedSharedDisplayID: CGDirectDisplayID = 0
    private var syncedVirtualDisplayID: CGDirectDisplayID = 0
    private var syncedCaptureActive = false
    private var syncedCaptureScopeGen: UInt64 = 0
    private var syncedSharedAXWindow: UITreeBuilder.PinnedWindow?
    /// Active transport identity, cleared synchronously on the transport queue
    /// as soon as `onState` reports `.failed` or `.cancelled` so synchronous
    /// main-thread unlock typing aborts without waiting for a main-queue hop.
    private var syncedLiveTransportID: ObjectIdentifier?
    /// This login session is off the screen (fast user switching: another
    /// user, or the login window for one, has it). Capture can't see the
    /// screen meanwhile, so the viewer is told why its picture froze
    /// (HOST_NOTICE). Guarded by `lockStateLock`; mutated on main.
    private var sessionOffScreen = false
    /// Live macOS screen-lock state (distributed notifications backed up by
    /// `CGSessionCopyCurrentDictionary`). Guarded by `lockStateLock`; mutated
    /// on main.
    private var screenLock = ScreenLockState(systemLocked: HostController.screenIsLocked)
    /// Main thread: short re-poll after `com.apple.screenIsUnlocked` if
    /// `CGSessionCopyCurrentDictionary` briefly still reports locked.
    private var unlockRecheckWork: DispatchWorkItem?
    /// Guarded by `lockStateLock`: single-slot reservation for an in-flight
    /// `UNLOCK_TYPE` request so ineligible/duplicate frames never queue up on `main`.
    private var unlockSlotBusy = false

    /// Any thread: true after `com.apple.screenIsUnlocked` fired while
    /// `CGSessionCopyCurrentDictionary` still lagged behind as locked.
    /// Stays true across retries (and retry exhaustion) until WindowServer
    /// confirms unlock or `com.apple.screenIsLocked` arrives.
    private var isUnlockNotificationPendingClear: Bool {
        lockStateLock.withLock { screenLock.unlockPendingClear }
    }

    /// Any thread: true whenever either our live lock tracker or
    /// `CGSessionCopyCurrentDictionary` reports the screen locked.
    private var isScreenLockedNow: Bool {
        lockStateLock.withLock { screenLock.isLocked } || Self.screenIsLocked
    }

    /// Any thread: true when this login session is not the active console
    /// session (Fast User Switching to another user or login window).
    private var isSessionOffScreenNow: Bool {
        lockStateLock.withLock { sessionOffScreen } || !Self.sessionIsOnConsole
    }

    /// Any thread: current single-window ID (`0` = full display).
    private var currentSingleWindowID: UInt32 {
        lockStateLock.withLock { syncedSingleWindowID }
    }

    /// Any thread: global-point bounds of the currently captured display plus
    /// its capture-scope generation (virtual display when capture runs on one,
    /// else the shared physical display). Nil when capture is inactive/revoked
    /// or its target display is unknown/offline — failing closed so AX queries
    /// never inspect an unshared physical display.
    private var currentSharedDisplayBoundsAndGen: (bounds: CGRect, generation: UInt64)? {
        let (active, vdid, sid, gen) = lockStateLock.withLock {
            (syncedCaptureActive, syncedVirtualDisplayID, syncedSharedDisplayID, syncedCaptureScopeGen)
        }
        guard active else { return nil }
        let display = vdid != 0 ? vdid : sid
        guard display != 0, CGDisplayIsOnline(display) != 0 else { return nil }
        let bounds = CGDisplayBounds(display)
        guard bounds.width > 0, bounds.height > 0 else { return nil }
        return (bounds, gen)
    }

    private var currentSharedDisplayBounds: CGRect? {
        currentSharedDisplayBoundsAndGen?.bounds
    }

    /// Invalidates cached `TEXT_FOCUS` geometry immediately when capture moves
    /// to another display, virtual display, resolution mode, or single window
    /// so stale coordinates never carry across a re-HELLO.
    private func invalidateTextFocusForScopeChange() {
        encodeQueue.async { [weak self] in
            self?.engine?.setTextFocus(.none)
        }
        textFocusWatch.refreshGateNow()
    }

    /// Any thread: active capture scope and scope generation for
    /// `UI_TREE_REQUEST`, or nil when capture is inactive/revoked or its target
    /// display is unknown. Comparing both scope and generation at delivery
    /// rejects an in-flight read that spanned a capture detach/reattach even
    /// when the display bounds match.
    private func currentUITreeScopeSnapshot() -> (scope: UITreeAccessScope, generation: UInt64)? {
        let (active, wid, vdid, sid, gen) = lockStateLock.withLock {
            (syncedCaptureActive, syncedSingleWindowID, syncedVirtualDisplayID,
             syncedSharedDisplayID, syncedCaptureScopeGen)
        }
        guard active else { return nil }
        if wid != 0 { return (.window(wid), gen) }
        let display = vdid != 0 ? vdid : sid
        guard display != 0, CGDisplayIsOnline(display) != 0 else { return nil }
        let bounds = CGDisplayBounds(display)
        guard bounds.width > 0, bounds.height > 0 else { return nil }
        return (.display(minX: bounds.minX, minY: bounds.minY, width: bounds.width, height: bounds.height), gen)
    }

    /// Any thread: `sessionOffScreen` > `screenLocked` > `none`.
    private func effectiveHostNotice(locked: Bool? = nil) -> UInt8 {
        let (offScreen, trackedLocked) = lockStateLock.withLock { (sessionOffScreen, screenLock.isLocked) }
        return HostNotice.effective(sessionOffScreen: offScreen,
                                    screenLocked: locked ?? (trackedLocked || Self.screenIsLocked))
    }

    /// The physical display the Host shares: the one capture started on,
    /// or the main display before that (main-thread).
    private var physicalDisplay: CGDirectDisplayID {
        sharedDisplayID != 0 && CGDisplayIsOnline(sharedDisplayID) != 0 ? sharedDisplayID : CGMainDisplayID()
    }

    /// Log every display mode change with its new size — the host's own
    /// switches log just before theirs, so an unannounced one is external
    /// (e.g. macOS putting the display back to native between reconnects).
    private func watchDisplayReconfiguration() {
        guard !displayWatchRegistered else { return }
        displayWatchRegistered = true
        refreshScreenLockState()
        CGDisplayRegisterReconfigurationCallback({ display, flags, info in
            guard let info, !flags.contains(.beginConfigurationFlag) else { return }
            let controller = Unmanaged<HostController>.fromOpaque(info).takeUnretainedValue()
            DispatchQueue.main.async { controller.displayReconfigured(display, flags: flags) }
        }, Unmanaged.passUnretained(self).toOpaque())
        // Waking from display sleep isn't always a reconfiguration.
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.screensDidWakeNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.refreshScreenLockState()
                self?.capture.displayMayBeBack()
            }
        }
        for (name, offScreen) in [(NSWorkspace.sessionDidResignActiveNotification, true),
                                  (NSWorkspace.sessionDidBecomeActiveNotification, false)] {
            NSWorkspace.shared.notificationCenter.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.sessionOffScreenChanged(offScreen) }
            }
        }
        let distributed = DistributedNotificationCenter.default()
        for (name, locked) in [(NSNotification.Name("com.apple.screenIsLocked"), true),
                               (NSNotification.Name("com.apple.screenIsUnlocked"), false)] {
            distributed.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.screenLockNotification(locked: locked) }
            }
        }
    }

    /// Main thread. Fast user switching took this session off the screen, or
    /// gave it back.
    private func sessionOffScreenChanged(_ offScreen: Bool) {
        let changed = lockStateLock.withLock { () -> Bool in
            guard offScreen != sessionOffScreen else { return false }
            sessionOffScreen = offScreen
            return true
        }
        guard changed else { return }
        onStatus(offScreen ? "this session went off the screen (another user) — telling the viewer"
                           : "this session is back on the screen")
        if offScreen {
            enumeratedWindows.removeAll { $0.windowID != singleWindowID }
        } else {
            refreshScreenLockState()
            capture.displayMayBeBack()
            if viewerWantsDisplayList, let active = transport, isLiveSession(active),
               singleWindowID == 0, !isScreenLockedNow, !isSessionOffScreenNow {
                sendDisplayList(for: active)
            }
        }
        let code = effectiveHostNotice()
        encodeQueue.async { [weak self] in self?.engine?.setHostNotice(code) }
        if offScreen { cancelPendingUnlock(replyState: UnlockState.failed) }
        textFocusWatch.refreshGateNow()
    }

    /// Main thread. `com.apple.screenIsLocked` / `com.apple.screenIsUnlocked`.
    private func screenLockNotification(locked: Bool) {
        if locked {
            let systemLocked = Self.screenLockReading ?? false
            unlockRecheckWork?.cancel()
            unlockRecheckWork = nil
            let changed = lockStateLock.withLock {
                screenLock.noteLockNotification(systemLocked: systemLocked, nowUS: MonotonicClock.nowUS)
            }
            if changed { handleScreenLockChanged(locked: true) }
        } else {
            // Cancel any pending remote unlock IMMEDIATELY on the first unlock
            // notification — even if `CGSSessionScreenIsLocked` lags behind —
            // so the password can never be typed into an unlocked desktop.
            // Do NOT reset `unlockCooldown` here: only a WindowServer-confirmed
            // unlock (`handleScreenLockChanged(locked: false)`) resets the budget.
            // If `CGSessionCopyCurrentDictionary` is unavailable (`nil`), treat
            // as still locked (fail closed) and recheck.
            let systemLocked = Self.screenLockReading ?? true
            cancelPendingUnlock(replyState: UnlockState.notLocked)
            let result = lockStateLock.withLock {
                screenLock.noteUnlockNotification(systemLocked: systemLocked)
            }
            if result.changed {
                unlockRecheckWork?.cancel()
                unlockRecheckWork = nil
                handleScreenLockChanged(locked: false)
            } else if result.needsRecheck {
                scheduleUnlockRecheck(remaining: 20)
            }
        }
    }

    /// Main thread: briefly re-poll `Self.screenIsLocked` after
    /// `com.apple.screenIsUnlocked` until WindowServer clears
    /// `CGSSessionScreenIsLocked`, so `HOST_NOTICE(none)` doesn't race a
    /// follow-up `WINDOW_SELECT(0)` that still sees locked.
    private func scheduleUnlockRecheck(remaining: Int) {
        unlockRecheckWork?.cancel()
        unlockRecheckWork = nil
        guard remaining > 0 else { return }
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.unlockRecheckWork = nil
            self.refreshScreenLockState()
            if self.lockStateLock.withLock({ self.screenLock.isLocked }) {
                self.scheduleUnlockRecheck(remaining: remaining - 1)
            }
        }
        unlockRecheckWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.1, execute: work)
    }

    /// Main thread: reconcile `screenLock` against `CGSessionCopyCurrentDictionary`.
    /// When the session dictionary is temporarily unavailable (`nil`), preserve
    /// existing lock state, `unlockPendingClear`, and cooldown unchanged.
    private func refreshScreenLockState() {
        guard let systemLocked = Self.screenLockReading else { return }
        let nowUS = MonotonicClock.nowUS
        let (changed, nowLocked) = lockStateLock.withLock { () -> (Bool, Bool) in
            let changed = screenLock.sync(systemLocked: systemLocked, nowUS: nowUS)
            return (changed, screenLock.isLocked)
        }
        guard changed else { return }
        if !nowLocked {
            unlockRecheckWork?.cancel()
            unlockRecheckWork = nil
        }
        handleScreenLockChanged(locked: nowLocked)
    }

    /// Main thread. The screen locked or unlocked: tell the viewer, drop any
    /// cached window list and revert single-window capture on lock, and sync
    /// the pasteboard counter on unlock.
    private func handleScreenLockChanged(locked: Bool) {
        onStatus(locked ? "screen locked" : "screen unlocked")
        let notice = effectiveHostNotice(locked: locked)
        encodeQueue.async { [weak self] in self?.engine?.setHostNotice(notice) }
        if locked {
            enumeratedWindows.removeAll()
            if singleWindowID != 0 {
                revertToDisplay(reason: "screen locked while sharing a single window — reverting to full display")
            }
        } else {
            cancelPendingUnlock(replyState: UnlockState.notLocked)
            unlockCooldown.recordObservedUnlock()
            clipboardChangeCount = NSPasteboard.general.changeCount
            if viewerWantsDisplayList, let active = transport, isLiveSession(active),
               singleWindowID == 0, !isScreenLockedNow, !isSessionOffScreenNow {
                sendDisplayList(for: active)
            }
        }
        textFocusWatch.refreshGateNow()
    }

    /// Main thread. One display's reconfiguration finished.
    private func displayReconfigured(_ display: CGDirectDisplayID, flags: CGDisplayChangeSummaryFlags) {
        capture.displayMayBeBack()
        if flags.contains(.unMirrorFlag) || flags.contains(.mirrorFlag) {
            // A virtual display's mirroring can be undone by the system.
            reapplyViewerModeIfReverted()
        }
        if flags.contains(.setModeFlag), display == physicalDisplay {
            lockStateLock.withLock { syncedCaptureScopeGen &+= 1 }
            invalidateTextFocusForScopeChange()
            let b = CGDisplayBounds(display)
            onStatus("display mode changed → \(Int(b.width))×\(Int(b.height)) pt")
            if let d = sharedDisplayPixelSize() {
                encodeQueue.async { [weak self] in self?.engine?.setHostDisplaySize(width: d.width, height: d.height) }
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
            if self.viewerWantsDisplayList, let targetTransport = self.transport,
               self.isLiveSession(targetTransport),
               self.singleWindowID == 0,
               !self.isScreenLockedNow, !self.isSessionOffScreenNow,
               self.agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) == nil {
                self.onStatus("displays changed — sending the viewer a fresh list")
                self.sendDisplayList(for: targetTransport)
            }
        }
    }

    /// Main thread. Brings a full-display capture back in line with its
    /// display after a change the Host didn't make: someone at the Mac
    /// picks another resolution, rearranges displays or makes another one
    /// main. Left alone, input and the cursor map through the old origin
    /// and size, so clicks land in the wrong place. The Host's own switches
    /// rebuild the capture as they make them, so by the time this runs
    /// those already match and nothing happens. Client Resolution is
    /// `reapplyViewerModeIfReverted`'s, and a virtual display is the
    /// Host's own.
    private func reconcileSharedDisplay() {
        guard isRunning, singleWindowID == 0, virtualDisplay == nil, capture.isCapturing,
              pendingDisplayRestore == nil else { return }
        let display = physicalDisplay
        let bounds = CGDisplayBounds(display)
        guard bounds.width > 0 else { return }
        if bounds.origin != contentOrigin {
            contentOrigin = bounds.origin
            onStatus("shared display moved to \(Int(bounds.minX)),\(Int(bounds.minY)) — input follows it")
        }
        guard appliedDisplayMode == nil else { return }
        if captureModified {
            // Scale: re-fit the downscaled capture to the display's new shape.
            guard let request = lastScaleRequest else { return }
            let size = CaptureGeometry.scaledSize(of: bounds.size, toFit: request,
                                                  maxPixelsPerPoint: Self.pixelsPerPoint(display))
            let clamped = CaptureGeometry.clamp(size.w, size.h)
            guard clamped.w != captureWidth || clamped.h != captureHeight else { return }
            onStatus("display changed to \(Int(bounds.width))×\(Int(bounds.height)) — capture re-fit to \(size.w)×\(size.h) px")
            restartCapture(pixelWidth: size.w, pixelHeight: size.h, pointScale: CGFloat(size.w) / bounds.width,
                           origin: bounds.origin, inSession: true)
        } else {
            guard let mode = CGDisplayCopyDisplayMode(display) else { return }
            let clamped = CaptureGeometry.clamp(mode.pixelWidth, mode.pixelHeight)
            guard clamped.w != captureWidth || clamped.h != captureHeight else { return }
            onStatus("display changed to \(Int(bounds.width))×\(Int(bounds.height)) — capture follows "
                     + "(\(mode.pixelWidth)×\(mode.pixelHeight) px)")
            restartCapture(pixelWidth: mode.pixelWidth, pixelHeight: mode.pixelHeight,
                           pointScale: CGFloat(mode.pixelWidth) / bounds.width,
                           origin: bounds.origin, inSession: true)
        }
    }

    /// Main thread. macOS can move the display off the viewer's Client
    /// Resolution mid-session (e.g. back to native 60 ms after a switch made
    /// on a connect right after display wake). Left alone, the viewer gets
    /// the whole native desktop scaled down for the session (the HELLO-time
    /// check only runs on a reconnect). Put it back after a short
    /// settle (0.15 s: every frame in the wrong mode is a full-screen change
    /// on a link still warming up); at most 3 times a minute, so a system
    /// that insists wins.
    private func reapplyViewerModeIfReverted() {
        if let vd = virtualDisplay {
            // Virtual display: what can be lost is the mirroring, or its 2×
            // mode (macOS picks the same-pixel 1× variant after a wake).
            guard vd.isOnline, !vd.isMirrored || !vd.isInMode, !displayReapplyPending else { return }
            displayReapplyPending = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [weak self] in
                guard let self else { return }
                self.displayReapplyPending = false
                guard self.virtualDisplay === vd, vd.isOnline, !vd.isMirrored || !vd.isInMode else { return }
                let cutoff = Date().addingTimeInterval(-60)
                self.displayReapplies.removeAll { $0 < cutoff }
                guard self.displayReapplies.count < 3 else { return }
                self.displayReapplies.append(Date())
                if !vd.isInMode {
                    vd.selectMode()
                    self.onStatus("virtual display left \(vd.widthPoints)×\(vd.heightPoints) @\(vd.scale)x — restored")
                }
                if !vd.isMirrored {
                    self.onStatus(vd.mirror(true) ? "mirroring to the virtual display was lost — restored"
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
            let cutoff = Date().addingTimeInterval(-60)
            self.displayReapplies.removeAll { $0 < cutoff }
            guard self.displayReapplies.count < 3 else {
                self.onStatus("display left \(applied.width)×\(applied.height) again — leaving it at "
                              + "\(Int(now.width))×\(Int(now.height)) (3 re-applies this minute)")
                return
            }
            self.displayReapplies.append(Date())
            let ok = self.setDisplayMode(mode, on: display)
            let after = CGDisplayBounds(display).size
            self.onStatus(ok && Int(after.width) == applied.width
                          ? "display reverted to \(Int(now.width))×\(Int(now.height)) — re-applied \(applied.width)×\(applied.height) for the viewer"
                          : "display reverted to \(Int(now.width))×\(Int(now.height)) — re-applying \(applied.width)×\(applied.height) refused")
        }
    }

    /// Main thread. Let viewers connect, from now until the Host quits: the listener
    /// runs, and the screen isn't captured until a viewer connects (`beginCapture`).
    /// Needs the identity, and Screen Recording: a viewer let into a Host that can't
    /// capture would see nothing.
    func startListening() {
        watchDisplayReconfiguration()
        _ = textFocusWatch
        guard !isListening, identity != nil else { return }
        // Preflight, not request: asking is the setup window's job (one
        // place, with context), not a bare system alert at launch.
        guard CGPreflightScreenCaptureAccess() else {
            onStatus("needs Screen Recording — grant Glass Act in System Settings › Privacy, then reopen")
            phase = .needsScreenRecording
            onPermissionProblem()
            return
        }
        isListening = true
        // (Glass Act's AV1 encoder compiles its kernels once; before they have, regions use HEVC)
        if Self.videoEnabled {
            HostVideoEncoders.prepare(Self.av1Encoder) { [weak self] ready in
                let detail = HostVideoEncoders.glassActReadinessSummary.map { " (\($0))" } ?? ""
                DispatchQueue.main.async {
                    self?.onStatus(ready ? "AV1: Glass Act's encoder ready\(detail)"
                                   : "AV1: Glass Act's encoder didn't start (its kernels didn't compile) — video is HEVC only")
                }
            }
        }
        phase = .starting
        ensureServer()
    }

    /// Main thread: something needs frames — a viewer's session (from the moment its
    /// transport is adopted), or a trace being recorded.
    private var captureWanted: Bool { transport != nil || isRecording }

    /// Main thread. Capture the display to share: the one chosen with Choose Display…,
    /// else the main display, with no picker step. Single-window mode ignores this (the
    /// viewer's pick swaps the filter to a single window).
    private func beginCapture() {
        pendingCaptureStop?.cancel()
        pendingCaptureStop = nil
        guard !isRunning, identity != nil else { return }
        guard CGPreflightScreenCaptureAccess() else {
            onStatus("can't capture: Screen Recording is off")
            phase = .needsScreenRecording
            onPermissionProblem()
            return
        }
        if let preferredFilter {
            start(filter: preferredFilter)
            return
        }
        Task {
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(
                    false, onScreenWindowsOnly: false)
                guard let display = CaptureTarget.pick(content.displays, wanted: CGMainDisplayID(), id: \.displayID) else {
                    // Asleep (or locked), or not listed yet: nothing to capture.
                    // Wake it and try again while the viewer (or the recording)
                    // waits. Never another display in its place (`pick`).
                    self.retryDefaultDisplay(after: 2, reason: "no display available to capture")
                    return
                }
                let filter = SCContentFilter(display: display, excludingWindows: [])
                let displayID = display.displayID
                DispatchQueue.main.async {
                    guard self.captureWanted else { return } // the viewer left meanwhile
                    self.start(filter: filter, displayID: displayID)
                }
            } catch {
                self.retryDefaultDisplay(after: 5, reason: "display enumeration failed: \(error.localizedDescription)")
            }
        }
    }

    private var defaultDisplayRetries = 0

    /// Any thread. Declare user activity (wakes a sleeping display — the
    /// same as a key press) and retry `beginCapture` until it runs, while
    /// something still wants frames.
    private func retryDefaultDisplay(after seconds: Double, reason: String) {
        DispatchQueue.main.async { [weak self] in
            guard let self, !self.isRunning, self.captureWanted else { return }
            self.defaultDisplayRetries += 1
            if self.defaultDisplayRetries == 1 || self.defaultDisplayRetries % 30 == 0 {
                self.onStatus("\(reason) — waking the display, retrying (attempt \(self.defaultDisplayRetries))")
            }
            var activity: IOPMAssertionID = 0
            IOPMAssertionDeclareUserActivity("Glass Act host starting" as CFString, kIOPMUserActiveLocal, &activity)
            DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { [weak self] in
                guard let self, !self.isRunning, self.captureWanted else { return }
                self.beginCapture()
            }
        }
    }

    /// Choose the display the next session shares (not while one runs).
    func presentPicker() {
        guard !isRunning, identity != nil else { return }
        // Accessory (menu-bar) apps are never active; without this the system
        // picker panel can appear behind other windows. (Menu action: main.)
        MainActor.assumeIsolated { NSApp.activate() }
        let picker = SCContentSharingPicker.shared
        var configuration = SCContentSharingPickerConfiguration()
        configuration.allowedPickerModes = [.singleDisplay]
        picker.configuration = configuration
        picker.add(self)
        picker.isActive = true
        picker.present(using: .display)
        onStatus("choose the display to share in the picker…")
    }

    // SCContentSharingPickerObserver (callbacks arrive off-main)

    func contentSharingPicker(_ picker: SCContentSharingPicker, didUpdateWith filter: SCContentFilter, for stream: SCStream?) {
        guard stream == nil else { return } // no live re-picking of a running stream
        let boxed = UnsafeSendableBox(filter)
        DispatchQueue.main.async { [self] in
            let picker = SCContentSharingPicker.shared
            picker.isActive = false
            picker.remove(self)
            preferredFilter = boxed.value
            onStatus("display chosen — shared when a viewer connects")
            if captureWanted && !isRunning { start(filter: boxed.value) }
        }
    }

    func contentSharingPicker(_ picker: SCContentSharingPicker, didCancelFor stream: SCStream?) {
        DispatchQueue.main.async { [self] in
            if !isRunning {
                let picker = SCContentSharingPicker.shared
                picker.isActive = false
                picker.remove(self)
                onStatus("picker cancelled")
            }
        }
    }

    func contentSharingPickerStartDidFailWithError(_ error: Error) {
        DispatchQueue.main.async { [self] in
            onStatus("picker failed: \(error.localizedDescription)")
        }
    }

    /// `displayID`: the display `filter` shows, when the caller knows it
    /// (the picker's filter doesn't say; it's found from the filter's rect).
    private func start(filter: SCContentFilter, displayID: CGDirectDisplayID? = nil) {
        guard !isRunning, identity != nil else { return }
        isRunning = true
        let scale = CGFloat(filter.pointPixelScale)
        let size = CaptureGeometry.clamp(Int(filter.contentRect.width * scale),
                                         Int(filter.contentRect.height * scale))
        pixelScale = scale * size.factor
        captureWidth = size.w
        captureHeight = size.h
        encodeQueue.async { [weak self] in self?.acceptsFrames = true } // ahead of its frames' drains
        let shared = displayID ?? Self.display(containing: filter.contentRect)
        sharedDisplayID = shared
        contentOrigin = shared != 0 ? CGDisplayBounds(shared).origin : filter.contentRect.origin
        lastFilter = filter
        capture.start(filter: filter, settings: CaptureSettings(width: size.w, height: size.h))
    }

    /// Main thread. What capture reports (`ScreenCapture.Event`).
    private func captureEvent(_ event: ScreenCapture<ScreenCaptureKitBackend>.Event) {
        switch event {
        case .started:
            break
        case let .startFailed(reason):
            isRunning = false
            lockStateLock.withLock {
                syncedCaptureActive = false
                syncedCaptureScopeGen &+= 1
            }
            if !CGPreflightScreenCaptureAccess() { phase = .needsScreenRecording }
            onStatus("capture failed: \(reason)")
            // A session can't go on without frames.
            if transport != nil { disconnectViewer(status: "capture failed — ending the session") }
        case .stoppedFromMenuBar:
            // The system's own control: the person at the Mac stopped the share.
            lockStateLock.withLock {
                syncedCaptureActive = false
                syncedCaptureScopeGen &+= 1
            }
            disconnectViewer(status: "sharing stopped from the menu bar — viewer disconnected")
            if isRecording { toggleRecording() }
            stopCaptureIfIdle(force: true)
        case .screenRecordingRevoked:
            lockStateLock.withLock {
                syncedCaptureActive = false
                syncedCaptureScopeGen &+= 1
            }
            phase = .needsScreenRecording
            onPermissionProblem()
        case let .recovered(_, filter, displayID):
            lastFilter = filter
            if virtualDisplay == nil, let displayID {
                // The shared display may have gone (unplugged): follow the
                // one capture fell back to.
                sharedDisplayID = displayID
                contentOrigin = CGDisplayBounds(displayID).origin
            }
            lockStateLock.withLock {
                syncedCaptureActive = isRunning && capture.isCapturing
                syncedCaptureScopeGen &+= 1
            }
            reconcileSharedDisplay()
        case .sharedWindowClosed:
            endSessionForClosedWindow()
        }
    }

    /// The display's current mode, pixels per point (2 for a Retina mode).
    private static func pixelsPerPoint(_ display: CGDirectDisplayID) -> CGFloat {
        guard let mode = CGDisplayCopyDisplayMode(display), mode.width > 0 else { return 2 }
        return CGFloat(mode.pixelWidth) / CGFloat(mode.width)
    }

    /// The display under the middle of `rect` (global points), or 0.
    private static func display(containing rect: CGRect) -> CGDirectDisplayID {
        var display: CGDirectDisplayID = 0
        var count: UInt32 = 0
        guard CGGetDisplaysWithPoint(CGPoint(x: rect.midX, y: rect.midY), 1, &display, &count) == .success,
              count > 0 else { return 0 }
        return display
    }

    /// Main thread. The shared window closed, or its app quit: end the
    /// session. Falling back to the whole display would suddenly show the
    /// viewer the entire desktop.
    private func endSessionForClosedWindow() {
        guard isRunning, singleWindowID != 0 else { return }
        onStatus("shared window closed on the host — ending the session")
        let closingTransport = transport
        if let closingTransport {
            let tid = ObjectIdentifier(closingTransport)
            disconnectingTransportID = tid
            if disconnectingMeta?.id != tid {
                disconnectingMeta = (tid, agentAccess.isSessionAgent(for: tid),
                                     agentAccess.snapshot.agentActive, agentTag)
            }
            agentAccess.endSession(transportID: tid)
            viewerWantsDisplayList = false
            closingTransport.revokeMedia()
        }
        let engineQueue = encodeQueue
        engineQueue.async { [weak self, weak closingTransport] in
            guard let self else { return }
            if self.engineAwaitsFrame === closingTransport {
                self.engineAwaitsFrame = nil
                self.engineStartPending = false
            }
            if let live = HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                                     deliveredBy: closingTransport) {
                live.revokeMedia()
                live.sendSharedWindowClosed()
            } else if let closingTransport, self.sessionTransport === closingTransport,
                      let bytes = ControlMessage.windowControl(action: WindowAction.endSession,
                                                               width: 0, height: 0).encodedForSend() {
                closingTransport.sendControl(Data(bytes))
            }
        }
        // Clear single-window state now, stop text focus / pending unlock
        // immediately, and leave `savedDisplayFilter` for `scheduleDisplayRestore`
        // once `closingTransport` finishes its 500 ms close grace (calling
        // `restartCapture` here would invoke `server.resetSession()` immediately
        // and cut off the close notice).
        cancelPendingUnlock()
        textFocusWatch.sessionEnded()
        singleWindowID = 0
        sharedAXWindow = nil
        originalWindowFrame = nil
        // Let the message reach the viewer, then close the originating connection only.
        Task { @MainActor [weak self, weak closingTransport] in
            try? await Task.sleep(for: .milliseconds(500))
            guard let self, let closingTransport, self.transport === closingTransport else { return }
            closingTransport.cancel()
        }
    }

    /// Main thread, 1 Hz (`ScreenCapture.checkHealth`).
    func checkCaptureHealth() {
        refreshScreenLockState()
        capture.checkHealth()
    }

    // MARK: - Display awake while a viewer watches

    private var displayAwakeAssertion: IOPMAssertionID = 0

    /// Main thread. A connected viewer needs a lit display (capture fails
    /// while it sleeps): wake it now and hold it awake until the viewer
    /// leaves — then idle sleep is the system's again.
    private func holdDisplayAwake(_ hold: Bool) {
        if hold {
            var activity: IOPMAssertionID = 0
            IOPMAssertionDeclareUserActivity("Glass Act viewer connected" as CFString, kIOPMUserActiveLocal, &activity)
            guard displayAwakeAssertion == 0 else { return }
            IOPMAssertionCreateWithName(kIOPMAssertionTypePreventUserIdleDisplaySleep as CFString,
                                        IOPMAssertionLevel(kIOPMAssertionLevelOn),
                                        "Glass Act viewer connected" as CFString, &displayAwakeAssertion)
        } else if displayAwakeAssertion != 0 {
            IOPMAssertionRelease(displayAwakeAssertion)
            displayAwakeAssertion = 0
        }
    }

    /// Main thread. Everything off — capture, any session, the listener: the Host is
    /// quitting.
    func stop() {
        isRunning = false
        isListening = false
        pendingCaptureStop?.cancel()
        pendingCaptureStop = nil
        phase = .stopped
        viewerConnectedAt = nil
        pendingLock?.cancel() // stopped locally: someone is at the Mac
        pendingLock = nil
        cancelPendingUnlock()
        textFocusWatch.sessionEnded()
        unlockRecheckWork?.cancel()
        unlockRecheckWork = nil
        pendingDisplayRestore?.cancel() // a queued restore would restart capture
        pendingDisplayRestore = nil
        lastFilter = nil
        captureModified = false
        lastScaleRequest = nil
        autoScaledDown = false
        autoScaleFull = nil
        autoScaleRecoverHoldS = 60
        autoScaleRecovered = false
        encodeQueue.async { [weak self] in self?.autoScaleRecovery = nil }
        clipboardTimer?.invalidate(); clipboardTimer = nil
        cursorImageTimer?.invalidate(); cursorImageTimer = nil
        restoreSharedWindowFrame()
        singleWindowID = 0
        savedDisplayFilter = nil
        sharedAXWindow = nil
        originalWindowFrame = nil
        restoreDisplayMode()
        sharedDisplayID = 0
        lockStateLock.withLock {
            syncedCaptureActive = false
            syncedVirtualDisplayID = 0
            syncedSharedAXWindow = nil
            syncedLiveTransportID = nil
            syncedCaptureScopeGen &+= 1
        }
        SCContentSharingPicker.shared.isActive = false
        SCContentSharingPicker.shared.remove(self)
        capture.stop()
        holdDisplayAwake(false)
        server?.cancel()
        server = nil
        let ending = transport
        transport = nil // before cancel: its .cancelled is then not "ours"
        ending?.cancel()
        tickTimer?.cancel()
        tickTimer = nil
        encodeQueue.async { [self] in
            engine = nil
            sessionTransport = nil
            engineAwaitsFrame = nil
            engineStartPending = false
            acceptsFrames = false
            lastFrame = nil
            frameWidth = 0
            frameHeight = 0
            if recordingArmed || recorder != nil {
                recordingArmed = false
                DispatchQueue.main.async { self.isRecording = false }
                closeRecorder(status: recorder != nil ? "stopped — trace saved: \(recordName)" : "stopped")
            } else {
                onStatus("stopped")
            }
        }
    }

    /// Main thread. Stops sharing and drains all file-writing queues so
    /// uninstall can delete traces and audit logs without racing pending writes.
    func stopAndDrainForUninstall() {
        stop()
        encodeQueue.sync {}
        traceQueue.sync {}
        agentAudit.close()
    }

    /// Main thread. Stop capturing once nothing needs frames — no session, no trace being
    /// recorded (`force`: the system stopped the stream itself) — and put back what a
    /// session changed: the display's mode, a shared window's frame. The listener stays.
    private func stopCaptureIfIdle(force: Bool = false) {
        pendingCaptureStop?.cancel()
        pendingCaptureStop = nil
        guard isRunning, force || !captureWanted else { return }
        isRunning = false
        pendingDisplayRestore?.cancel()
        pendingDisplayRestore = nil
        lastFilter = nil
        captureModified = false
        lastScaleRequest = nil
        autoScaledDown = false
        autoScaleFull = nil
        autoScaleRecoverHoldS = 60
        autoScaleRecovered = false
        captureWidth = 0
        captureHeight = 0
        clipboardTimer?.invalidate(); clipboardTimer = nil
        cursorImageTimer?.invalidate(); cursorImageTimer = nil
        restoreSharedWindowFrame()
        singleWindowID = 0
        savedDisplayFilter = nil
        sharedAXWindow = nil
        originalWindowFrame = nil
        restoreDisplayMode()
        sharedDisplayID = 0
        lockStateLock.withLock {
            syncedCaptureActive = false
            syncedVirtualDisplayID = 0
            syncedSharedAXWindow = nil
            syncedCaptureScopeGen &+= 1
        }
        capture.stop()
        encodeQueue.async { [weak self] in
            guard let self else { return }
            self.acceptsFrames = false
            self.autoScaleRecovery = nil
            self.lastFrame = nil
            self.frameWidth = 0
            self.frameHeight = 0
        }
        onStatus("capture stopped — nobody watching; still listening")
    }

    /// Main thread. A session ended: stop capturing once the viewer isn't coming straight
    /// back — a moment after one that left on purpose (its display restore runs first),
    /// `lockGraceSeconds` after a dropped connection, whose reconnect then resumes without
    /// restarting capture. A new session cancels it (`beginCapture`, `adopt`).
    private func scheduleCaptureStop(clean: Bool) {
        pendingCaptureStop?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.stopCaptureIfIdle() }
        pendingCaptureStop = work
        DispatchQueue.main.asyncAfter(deadline: .now() + (clean ? 1 : Double(Self.lockGraceSeconds)), execute: work)
    }

    /// Main thread. The person at the Mac ends the session (the menu, or the system's own
    /// screen-sharing control): no lock after it — someone is here. Capture stops a moment
    /// later, as after a viewer that left on purpose.
    func disconnectViewer(status: String = "viewer disconnected from this Mac") {
        // Someone is at the Mac: no lock, also not one pending from a viewer that dropped.
        pendingLock?.cancel()
        pendingLock = nil
        guard let targetTransport = transport else { return }
        let tid = ObjectIdentifier(targetTransport)
        disconnectingTransportID = tid
        if disconnectingMeta?.id != tid {
            disconnectingMeta = (tid, agentAccess.isSessionAgent(for: tid),
                                 agentAccess.snapshot.agentActive, agentTag)
        }
        agentAccess.endSession(transportID: tid)
        cancelPendingUnlock()
        textFocusWatch.sessionEnded()
        viewerWantsDisplayList = false
        endedHere = true
        targetTransport.revokeMedia()
        onStatus(status)
        // Over, not interrupted: the viewer doesn't redial (WindowAction.endSession, the
        // message a closed shared window sends). Stop all outbound media immediately,
        // then close once the close notice has had time to land; its .cancelled runs
        // the usual teardown (transportStateChanged).
        encodeQueue.async { [weak self, weak targetTransport] in
            guard let self else { return }
            if self.engineAwaitsFrame === targetTransport {
                self.engineAwaitsFrame = nil
                self.engineStartPending = false
            }
            if let live = HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                                     deliveredBy: targetTransport) {
                live.revokeMedia()
                live.sendSharedWindowClosed()
            } else if let targetTransport, self.sessionTransport === targetTransport,
                      let bytes = ControlMessage.windowControl(action: WindowAction.endSession,
                                                               width: 0, height: 0).encodedForSend() {
                // Local disconnect arrived before capture delivered the first frame
                // (so no HostEngine exists yet): still tell the viewer not to redial.
                targetTransport.sendControl(Data(bytes))
            }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self, weak targetTransport] in
            guard let self, let targetTransport, self.transport === targetTransport else { return }
            targetTransport.cancel()
        }
    }

    /// Main thread: a session is up (Disconnect Viewer is offered).
    var hasViewer: Bool { viewerSessionLive }

    // MARK: - Clipboard sync (main thread)

    private func startClipboardSync(_ send: @escaping @Sendable (UInt8, [UInt8]) -> Void) {
        clipboardChangeCount = NSPasteboard.general.changeCount
        clipboardTimer?.invalidate()
        clipboardTimer = Timer.scheduledTimer(withTimeInterval: 0.4, repeats: true) { [weak self] _ in
            guard let self else { return }
            guard !self.isScreenLockedNow, !self.isSessionOffScreenNow else { return }
            let pb = NSPasteboard.general
            guard pb.changeCount != self.clipboardChangeCount else { return }
            self.clipboardChangeCount = pb.changeCount
            // Not a password manager's concealed or one-time item (§13).
            guard ClipboardSync.mayShare(types: pb.types?.map(\.rawValue) ?? []),
                  let str = pb.string(forType: .string) else { return }
            let bytes = Array(str.utf8)
            var h = Hasher(); h.combine(bytes); let hash = h.finalize()
            guard hash != self.lastClipboardHash else { return } // echo of an inbound apply
            self.lastClipboardHash = hash
            send(1, bytes)
        }
    }

    private func applyInboundClipboard(_ format: UInt8, _ data: [UInt8]) {
        guard format == 1, let str = String(bytes: data, encoding: .utf8) else { return }
        var h = Hasher(); h.combine(data); let hash = h.finalize()
        guard hash != lastClipboardHash else { return }
        lastClipboardHash = hash
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(str, forType: .string)
        clipboardChangeCount = pb.changeCount // our own apply must not re-send
    }

    /// Inject a remote input event (engineQueue → CGEvent). Canvas pixels map
    /// to a global display point via the same origin/scale the cursor uses.
    /// Requires Accessibility (TCC): CGEventPost is silently ignored without
    /// it, so we prompt once.
    /// Canvas pixels per display point, for input, cursor reports and dirty
    /// rects. Full-display capture: measured from the display's CURRENT
    /// size every time — the configured scale assumes a display-mode switch
    /// happened, and when macOS refuses one (at the lock screen) clicks
    /// would land 78 % off (2.0 used where the native display needs 1.125).
    /// Window capture: the stored scale (the window, not the display).
    private var mappingScale: CGFloat {
        guard currentSingleWindowID == 0, captureWidth > 0 else { return pixelScale }
        var display = CGMainDisplayID()
        var count: UInt32 = 0
        let probe = CGPoint(x: contentOrigin.x + 1, y: contentOrigin.y + 1)
        if CGGetDisplaysWithPoint(probe, 1, &display, &count) != .success || count == 0 {
            display = CGMainDisplayID()
        }
        let w = CGDisplayBounds(display).width
        return w > 0 ? CGFloat(captureWidth) / w : pixelScale
    }

    /// The pixel size of the display a full-display session shares (its current mode's: a 5K
    /// display at 5120 × 2880 however the picture is scaled), for HOST_DISPLAY; nil while one window
    /// is shared.
    private func sharedDisplayPixelSize() -> (width: Int, height: Int)? {
        guard singleWindowID == 0 else { return nil }
        var display = physicalDisplay
        var count: UInt32 = 0
        let probe = CGPoint(x: contentOrigin.x + 1, y: contentOrigin.y + 1)
        if CGGetDisplaysWithPoint(probe, 1, &display, &count) != .success || count == 0 { display = physicalDisplay }
        guard let mode = CGDisplayCopyDisplayMode(display), mode.pixelWidth > 0 else { return nil }
        return (mode.pixelWidth, mode.pixelHeight)
    }

    private func injectInput(kind rawKind: Int, canvasX: Int, canvasY: Int, a: Int, b: Int,
                             transportID: ObjectIdentifier) {
        let raw = UInt8(truncatingIfNeeded: rawKind)
        let kind = Int(raw & InputFlags.kindMask)
        let agentInput = raw & InputFlags.agent != 0 || agentAccess.isSessionAgent(for: transportID)
        // Releasing what this session holds always goes through (a denied
        // mouse-up would leave a button stuck down), except for a key that
        // may only watch. A release of something it doesn't hold is input
        // like any other: it would end the person's own drag, or lift
        // their modifier.
        let release = (kind == 3 && mouseButtonsDown & (1 << b) != 0) || (kind == 6 && keysDown.contains(canvasX))
        if let denial = agentAccess.admit(transportID: transportID, agentInput: agentInput && !release) {
            if kind != 1 { agentAudit.denied(Self.inputName(kind), denial.reason) }
            return
        }
        if agentInput && !release && (isScreenLockedNow || isSessionOffScreenNow) {
            if kind != 1 { agentAudit.denied(Self.inputName(kind), "agents cannot send input while the screen is locked or off console") }
            return
        }
        if agentInput, kind == 2 || kind == 4 || kind == 5 || kind == 7 {
            agentAudit.log("\(agentTag) \(Self.inputName(kind)) \(kind == 5 ? Self.auditKey(code: canvasX, flags: a) : "at \(canvasX),\(canvasY)")"
                           + (kind == 2 ? " button \(b) count \(max(1, a))" : "") + (kind == 4 || kind == 7 ? " by \(a),\(b)" : ""))
        }
        guard ensureAccessibility() else { return }
        if !loggedFirstInject {
            loggedFirstInject = true
            onStatus("remote input active (first event kind \(kind))")
        }
        let scale = mappingScale
        // (sharing a display, the pointer stays on it: a drag past the picture's edge
        // doesn't land on a neighbouring screen the viewer can't see)
        let (canvasX, canvasY) = currentSingleWindowID == 0
            ? PointerInput.onPicture(kind: kind, x: canvasX, y: canvasY, width: captureWidth, height: captureHeight)
            : (canvasX, canvasY)
        let gx = contentOrigin.x + CGFloat(canvasX) / scale
        let gy = contentOrigin.y + CGFloat(canvasY) / scale
        let pt = CGPoint(x: gx, y: gy)
        switch kind {
        case 1: // move (or drag if a button is held)
            if mouseButtonsDown != 0 {
                let (type, button) = draggedTypeForHeldButton()
                post(mouse: type, at: pt, button: button, clickState: heldClickState)
            } else {
                post(mouse: .mouseMoved, at: pt, button: .left)
            }
        case 2, 3: // down / up
            let button: CGMouseButton = b == 1 ? .right : (b == 2 ? .center : .left)
            let bit = 1 << b
            if kind == 2 { mouseButtonsDown |= bit } else { mouseButtonsDown &= ~bit }
            if kind == 3 { textFocusWatch.poke() }
            let type: CGEventType
            switch (kind, button) {
            case (2, .left): type = .leftMouseDown
            case (3, .left): type = .leftMouseUp
            case (2, .right): type = .rightMouseDown
            case (3, .right): type = .rightMouseUp
            case (2, _): type = .otherMouseDown
            default: type = .otherMouseUp
            }
            // The viewer's click count (0 is read as 1): a double-click is
            // two downs/ups with click state 1 then 2 — stamped 1 every
            // time, apps would see only single clicks.
            let clickState = Int64(max(1, min(a, 32)))
            if kind == 2 { heldClickState = clickState }
            post(mouse: type, at: pt, button: button, clickState: clickState)
        case 4, 7: // scroll: 4 = lines (wheel mouse), 7 = points (trackpad)
            if let ev = CGEvent(scrollWheelEvent2Source: nil, units: kind == 7 ? .pixel : .line,
                                wheelCount: 2, wheel1: Int32(b), wheel2: Int32(a), wheel3: 0) {
                ev.post(tap: .cghidEventTap)
            }
        case 5, 6: // key down / up
            // A down for a key already down is the Viewer's key repeat: mark it
            // one, as a keyboard's repeats are (and Screen Sharing's), so apps
            // and VMs don't read it as a fresh press.
            let repeated = kind == 5 && keysDown.contains(canvasX)
            if kind == 5 { keysDown.insert(canvasX) } else { keysDown.remove(canvasX); textFocusWatch.poke() }
            if let ev = CGEvent(keyboardEventSource: keySource, virtualKey: CGKeyCode(canvasX),
                                keyDown: kind == 5) {
                if repeated { ev.setIntegerValueField(.keyboardEventAutorepeat, value: 1) }
                // Keep the flags a key carries itself (numeric pad and
                // function on arrows and the like), which an agent's flags
                // may leave out; replacing them made a ← unlike a real one.
                // Not for modifier keys (54–63): fn's own flag would keep fn
                // held through its key-up.
                let own = (54...63).contains(canvasX) ? []
                    : ev.flags.intersection([.maskNumericPad, .maskSecondaryFn])
                // And each held modifier's side, as a keyboard's events carry
                // it: a virtual machine's view goes by those bits (⌘V reached a
                // VM as V without them).
                let flags = KeyModifiers.posted(UInt32(bitPattern: Int32(a)), heldKeyCodes: keysDown)
                ev.flags = CGEventFlags(rawValue: UInt64(flags)).union(own)
                ev.post(tap: .cghidEventTap)
            }
        default: break
        }
    }

    /// Main: agent policy changed (toggle, pause, time limit, session) —
    /// tell an active agent whether its input is accepted now.
    func agentPolicyChanged() {
        textFocusWatch.refreshGateNow()
        guard let targetTransport = transport, isLiveSession(targetTransport) else { return }
        let snap = agentAccess.snapshot
        if snap.agentActive { cancelPendingUnlock(replyState: UnlockState.failed) }
        guard snap.agentActive else { return }
        let scope = agentAccess.scope(transportID: ObjectIdentifier(targetTransport))
        if !scope.control { viewerWantsDisplayList = false }
        encodeQueue.async { [weak self, weak targetTransport] in
            guard let self else { return }
            HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                       deliveredBy: targetTransport)?.sendAgentScope(control: scope.control,
                                                                                     reason: scope.reason)
        }
    }

    /// Main: the person here paused or resumed the agent from the menu.
    func pauseAgent() {
        agentAccess.pause("paused from the Glass Act Host menu")
        agentAudit.log("\(agentTag) paused by the person at this Mac")
    }

    func resumeAgent() {
        agentAccess.resume()
        agentAudit.log("\(agentTag) resumed by the person at this Mac")
    }

    static func inputName(_ kind: Int) -> String {
        switch kind {
        case 1: "move"
        case 2: "mouse down"
        case 3: "mouse up"
        case 4, 7: "scroll"
        case 5: "key down"
        case 6: "key up"
        default: "input \(kind)"
        }
    }

    /// "agent claude" — how the audit log names whoever is driving.
    var agentTag: String {
        let label = agentAccess.snapshot.label
        return label.isEmpty || label == "agent" ? "agent" : "agent \(label)"
    }

    var sessionPeerSummary: String {
        guard let peer = transport?.peerCertificate ?? sessionTransport?.peerCertificate else { return "viewer key unknown" }
        let isAgent = authorizedViewers.isAgentPeer(peer)
        return "\(isAgent ? "agent" : "viewer") key \(QUICIdentity.abbreviatedKeyString(peer.fingerprint))"
    }

    /// TEXT_INPUT → Unicode key events (20 UTF-16 units per event, the most
    /// apps take at once; never splitting a surrogate pair). Newlines and
    /// tabs press Return and Tab, so forms submit and fields advance the way
    /// typing does.
    private func injectText(_ text: String) {
        guard ensureAccessibility() else { return }
        func press(_ code: CGKeyCode) {
            for down in [true, false] {
                CGEvent(keyboardEventSource: keySource, virtualKey: code, keyDown: down)?.post(tap: .cghidEventTap)
            }
        }
        func type(_ run: Substring) {
            let units = Array(run.utf16)
            var i = 0
            while i < units.count {
                var end = min(i + 20, units.count)
                if end < units.count, UTF16.isTrailSurrogate(units[end]) { end -= 1 }
                let chunk = Array(units[i..<end])
                for down in [true, false] {
                    guard let ev = CGEvent(keyboardEventSource: keySource, virtualKey: 0, keyDown: down) else { continue }
                    ev.flags = []
                    ev.keyboardSetUnicodeString(stringLength: chunk.count, unicodeString: chunk)
                    ev.post(tap: .cghidEventTap)
                }
                i = end
            }
        }
        var run = text[...]
        while let idx = run.firstIndex(where: { $0 == "\n" || $0 == "\r" || $0 == "\r\n" || $0 == "\t" }) {
            type(run[..<idx])
            press(run[idx] == "\t" ? 48 : 36)
            run = run[run.index(after: idx)...]
        }
        type(run)
    }

    /// Encode queue. The session ended: let go of every key and button it
    /// still held (a dropped connection never sends the ups), so nothing,
    /// a ⌘ above all, stays down for the person here or the next session.
    private func releaseHeldInput() {
        defer {
            keysDown.removeAll()
            mouseButtonsDown = 0
        }
        guard (!keysDown.isEmpty || mouseButtonsDown != 0), AXIsProcessTrusted() else { return }
        for code in keysDown {
            guard let ev = CGEvent(keyboardEventSource: keySource, virtualKey: CGKeyCode(code), keyDown: false) else { continue }
            ev.flags = []
            ev.post(tap: .cghidEventTap)
        }
        let at = CGEvent(source: nil)?.location ?? .zero
        for (bit, type, button) in [(0, CGEventType.leftMouseUp, CGMouseButton.left),
                                    (1, .rightMouseUp, .right), (2, .otherMouseUp, .center)]
        where mouseButtonsDown & (1 << bit) != 0 {
            post(mouse: type, at: at, button: button)
        }
        onStatus("session ended with input held — released \(keysDown.count) key(s)"
                 + (mouseButtonsDown != 0 ? " and the mouse" : ""))
    }

    private func draggedTypeForHeldButton() -> (CGEventType, CGMouseButton) {
        if mouseButtonsDown & 0b010 != 0 { return (.rightMouseDragged, .right) }
        if mouseButtonsDown & 0b100 != 0 { return (.otherMouseDragged, .center) }
        return (.leftMouseDragged, .left)
    }

    private func post(mouse type: CGEventType, at pt: CGPoint,
                      button: CGMouseButton, clickState: Int64 = 0) {
        guard let ev = CGEvent(mouseEventSource: nil, mouseType: type,
                               mouseCursorPosition: pt, mouseButton: button) else { return }
        if clickState > 0 { ev.setIntegerValueField(.mouseEventClickState, value: clickState) }
        ev.post(tap: .cghidEventTap)
    }

    /// A key-down for the audit log: shortcuts (⌘, ⌃ or ⌥ held) by key code;
    /// anything else typed is only counted, since the codes in order spell
    /// out what was typed, which may be a password (§14).
    static func auditKey(code: Int, flags: Int) -> String {
        let raw = CGEventFlags(rawValue: UInt64(UInt32(bitPattern: Int32(truncatingIfNeeded: flags))))
        guard !raw.isDisjoint(with: [.maskCommand, .maskControl, .maskAlternate]) else { return "(typing: key not recorded)" }
        return "key \(code) flags \(String(raw.rawValue, radix: 16))"
    }

    // MARK: - Text focus (§4.10, TEXT_FOCUS 0x64)

    /// encodeQueue only: fast in-memory policy & scope check for `TEXT_FOCUS`
    /// (excluding `engine.isRunning`, so `queryGate` can distinguish a policy
    /// suppression from a transient mid-rebuild `.helloSent` state).
    /// `TextFocusWatch.currentFocus` verifies live console & lock state off
    /// `encodeQueue` before touching Accessibility.
    private func isTextFocusPolicyAllowedOnEncodeQueue(transport: QUICTransport, engine: HostEngine) -> Bool {
        guard engine.isBound(to: transport), !engine.contentPaused, !engine.mediaRevoked else { return false }
        let (active, locked, offScreen, singleWindow) = lockStateLock.withLock {
            (syncedCaptureActive, screenLock.isLocked, sessionOffScreen, syncedSingleWindowID)
        }
        guard active, !locked, !offScreen, singleWindow == 0 else { return false }
        return agentAccess.admitShare(transportID: ObjectIdentifier(transport)) == nil
    }

    /// Main thread, once: constructs `TextFocusWatch` with immutable callbacks
    /// bound to `HostControlDelivery`, capture-scope generation, and
    /// engine-owned `setTextFocus`.
    private func makeTextFocusWatch() -> TextFocusWatch {
        TextFocusWatch(
            queryGate: { [weak self] reply in
                guard let self else { reply(.inactive); return }
                self.encodeQueue.async { [weak self] in
                    guard let self,
                          let engine = self.engine,
                          let transport = self.sessionTransport,
                          engine.isBound(to: transport) else {
                        reply(.inactive)
                        return
                    }
                    guard self.isTextFocusPolicyAllowedOnEncodeQueue(transport: transport, engine: engine),
                          let (bounds, gen) = self.currentSharedDisplayBoundsAndGen else {
                        reply(.suppressed(transport))
                        return
                    }
                    // Mid-rebuild (`.helloSent`): stay `.inactive` rather than
                    // emitting `.suppressed`, avoiding `.none` flicker across
                    // same-display resize/auto-scale rebuilds.
                    guard engine.isRunning else {
                        reply(.inactive)
                        return
                    }
                    reply(.active(transport, bounds, gen))
                }
            },
            deliver: { [weak self] transport, expectedGen, focus in
                guard let self else { return }
                self.encodeQueue.async { [weak self, weak transport] in
                    guard let self, let transport,
                          let live = HostControlDelivery.engine(current: self.engine,
                                                                sessionTransport: self.sessionTransport,
                                                                deliveredBy: transport) else { return }
                    if let expectedGen {
                        // Drop stale AX geometry if capture switched displays
                        // or windows while Accessibility ran.
                        let currentGen = self.lockStateLock.withLock { self.syncedCaptureScopeGen }
                        guard expectedGen == currentGen else { return }
                    }
                    // Re-verify eligibility right before delivering in case
                    // lock, single-window, pause, or View Only took effect
                    // while the AX query ran. Do not downgrade on `!live.isRunning`:
                    // `HostEngine.setTextFocus` buffers updates across `.helloSent`
                    // and flushes them as soon as `HELLO_OK` completes.
                    let effective: WireTextFocus
                    if focus.hasText {
                        effective = self.isTextFocusPolicyAllowedOnEncodeQueue(transport: transport, engine: live)
                            ? focus : WireTextFocus.none
                    } else {
                        effective = WireTextFocus.none
                    }
                    live.setTextFocus(effective)
                }
            })
    }

    // MARK: - Remote unlock (§4.10, UNLOCK_TYPE 0x67 / UNLOCK_STATE 0x68)

    private enum UnlockPostResult {
        case typed
        case nothingTyped(reason: String)
        case typedWithoutReturn
    }

    /// Main-thread state for a pending unlock request (at most one in flight).
    private var pendingUnlockSecret: SecretBytes?
    private var pendingUnlockTransport: QUICTransport?
    private var unlockGate: UnlockTypingGate?
    private var unlockGateTimer: DispatchSourceTimer?
    private var unlockGateStart: TimeInterval = 0
    private var unlockFieldSignal: String?
    private var unlockWakeAssertion: IOPMAssertionID = 0
    private var unlockCooldown = UnlockCooldown()

    /// Any thread: whether `peer` is an explicitly confirmed, controlling human
    /// viewer (`approvedAs == .viewer`, never agents, never legacy `.unknown`,
    /// never View Only) permitted to use `UNLOCK_TYPE`.
    private func canRemoteUnlock(peer: QUICTransport.PeerCertificate?) -> Bool {
        guard let peer,
              !peer.isAgent,
              let entry = authorizedViewers.entry(for: peer.fingerprint),
              !entry.isAgent,
              entry.approvedAs == .viewer,
              !entry.viewOnly else { return false }
        return true
    }

    private func replyUnlock(_ state: UInt8, to targetTransport: QUICTransport?) {
        encodeQueue.async { [weak self, weak targetTransport] in
            guard let self else { return }
            HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                       deliveredBy: targetTransport)?.sendUnlockState(state)
        }
    }

    private func releaseUnlockSlot() {
        lockStateLock.withLock { unlockSlotBusy = false }
    }

    /// Main thread: validates session, unlock-notification lag, cooldown,
    /// console ownership, lock state, and Accessibility, then arms
    /// `UnlockTypingGate`. Takes ownership of `secret` and the reserved slot,
    /// wiping `secret` and releasing the slot on every exit path.
    private func typeUnlockPassword(_ secret: SecretBytes, for targetTransport: QUICTransport) {
        let now = ProcessInfo.processInfo.systemUptime
        if pendingUnlockSecret != nil {
            secret.wipe()
            onStatus("unlock request: another request is already waiting; ignored")
        } else if isUnlockNotificationPendingClear {
            secret.wipe()
            releaseUnlockSlot()
            onStatus("unlock request: screen already unlocking, nothing typed")
            replyUnlock(UnlockState.notLocked, to: targetTransport)
        } else if !unlockCooldown.isAllowed(now: now) {
            secret.wipe()
            releaseUnlockSlot()
            onStatus("unlock request: throttled (cooldown active); refused")
            replyUnlock(UnlockState.failed, to: targetTransport)
        } else if isSessionOffScreenNow {
            secret.wipe()
            releaseUnlockSlot()
            onStatus("unlock request: session is off console, nothing typed")
            replyUnlock(UnlockState.failed, to: targetTransport)
        } else if !Self.screenIsLocked {
            secret.wipe()
            releaseUnlockSlot()
            onStatus("unlock request: screen not locked, nothing typed")
            replyUnlock(UnlockState.notLocked, to: targetTransport)
        } else if !ensureAccessibility() {
            secret.wipe()
            releaseUnlockSlot()
            onStatus("unlock request: no Accessibility, nothing typed")
            replyUnlock(UnlockState.failed, to: targetTransport)
        } else {
            pendingUnlockSecret = secret
            pendingUnlockTransport = targetTransport
            unlockGate = UnlockTypingGate(now: now)
            unlockGateStart = now
            unlockFieldSignal = nil
            let t = DispatchSource.makeTimerSource(queue: .main)
            t.schedule(deadline: .now(), repeating: UnlockTypingGate.interval)
            t.setEventHandler { [weak self] in self?.unlockGateTick() }
            unlockGateTimer = t
            onStatus("unlock request: waiting for the lock screen to be ready")
            t.resume()
        }
    }

    /// Main thread, every 0.1 s while an unlock request is waiting.
    private func unlockGateTick() {
        guard var gate = unlockGate else { return }
        guard let targetTransport = pendingUnlockTransport, isLiveSession(targetTransport) else {
            cancelPendingUnlock()
            return
        }
        let tid = ObjectIdentifier(targetTransport)
        guard canRemoteUnlock(peer: targetTransport.peerCertificate),
              !agentAccess.isAgentDriving(for: tid),
              agentAccess.admit(transportID: tid, agentInput: false) == nil else {
            cancelPendingUnlock(replyState: UnlockState.failed)
            onStatus("unlock request: viewer no longer permitted to unlock; cancelled")
            return
        }
        if isUnlockNotificationPendingClear {
            cancelPendingUnlock(replyState: UnlockState.notLocked)
            onStatus("unlock request: screen already unlocking, nothing typed")
            return
        }
        let signal = TextFocusWatch.lockScreenFieldSignal()
        if let signal { unlockFieldSignal = signal }
        let onConsole = !isSessionOffScreenNow
        let screen = UnlockLockScreen(
            onConsole: onConsole,
            locked: Self.screenIsLocked && !isUnlockNotificationPendingClear,
            displayAwake: CGDisplayIsAsleep(CGMainDisplayID()) == 0,
            fieldReady: signal != nil)
        let step = gate.step(now: ProcessInfo.processInfo.systemUptime, screen)
        unlockGate = gate
        let waited = String(format: "%.1f", ProcessInfo.processInfo.systemUptime - unlockGateStart)
        switch step {
        case .wait, .finished:
            return
        case .wakeDisplay:
            if unlockWakeAssertion != 0 {
                IOPMAssertionRelease(unlockWakeAssertion)
                unlockWakeAssertion = 0
            }
            var activity: IOPMAssertionID = 0
            if IOPMAssertionDeclareUserActivity("Glass Act unlock" as CFString, kIOPMUserActiveLocal, &activity) == kIOReturnSuccess {
                unlockWakeAssertion = activity
            }
            onStatus("unlock request: display asleep, waking it")
        case .type:
            // Re-verify immediately before posting events.
            guard !isSessionOffScreenNow else {
                cancelPendingUnlock(replyState: UnlockState.failed)
                onStatus("unlock request: session left console before typing, nothing typed")
                return
            }
            guard !isUnlockNotificationPendingClear, Self.screenIsLocked else {
                cancelPendingUnlock(replyState: UnlockState.notLocked)
                onStatus("unlock request: screen unlocked before typing, nothing typed")
                return
            }
            guard TextFocusWatch.lockScreenFieldSignal() != nil else {
                cancelPendingUnlock(replyState: UnlockState.failed)
                onStatus("unlock request: lock screen password field disappeared before typing, nothing typed")
                return
            }
            onStatus("unlock request: lock screen ready after \(waited) s (\(unlockFieldSignal ?? "loginwindow secure entry"))")
            guard let secret = pendingUnlockSecret else {
                cancelPendingUnlock(replyState: UnlockState.failed)
                return
            }
            let result = postUnlockPassword(secret, for: targetTransport)
            cancelPendingUnlock()
            switch result {
            case .typed:
                unlockCooldown.recordAttempt(now: ProcessInfo.processInfo.systemUptime)
                onStatus("unlock request: typed unlock password and Return")
                replyUnlock(UnlockState.typed, to: targetTransport)
                scheduleUnlockRecheck(remaining: 30)
            case let .nothingTyped(reason):
                onStatus("unlock request: \(reason), nothing typed")
                replyUnlock(UnlockState.failed, to: targetTransport)
            case .typedWithoutReturn:
                unlockCooldown.recordAttempt(now: ProcessInfo.processInfo.systemUptime)
                onStatus("unlock request: lock screen state changed mid-typing; Return not posted")
                replyUnlock(UnlockState.failed, to: targetTransport)
            }
        case .notLocked:
            cancelPendingUnlock(replyState: UnlockState.notLocked)
            onStatus("unlock request: screen unlocked while waiting, nothing typed")
        case .notReady:
            let lastSignal = unlockFieldSignal ?? "none"
            cancelPendingUnlock(replyState: UnlockState.failed)
            onStatus("unlock request: lock screen not ready after \(waited) s (on console: \(screen.onConsole), "
                     + "display awake: \(screen.displayAwake), field signal: \(lastSignal)), nothing typed")
        }
    }

    /// Main thread: transcodes UTF-8 directly into a wiped UTF-16 buffer (no
    /// `String` or slice copies), pre-builds all `CGEvent`s from the dedicated
    /// main-thread `unlockKeySource`, and re-verifies live lock-screen readiness
    /// (`kCGSSessionSecureInputPID` owned by system `loginwindow`, locked, on
    /// console, no pending unlock notification) immediately before every chunk
    /// pair and before Return (keyCode 36). Posts to `.cghidEventTap` (same
    /// HID path manual Screen Sharing typing uses; `loginwindow` ignores
    /// user-space `CGEventPostToPid`). Never logs the password or its length.
    private func postUnlockPassword(_ secret: SecretBytes, for targetTransport: QUICTransport) -> UnlockPostResult {
        let tid = ObjectIdentifier(targetTransport)
        func stillAuthorizedAndLocked() -> Bool {
            lockStateLock.withLock { syncedLiveTransportID == tid }
                && isLiveSession(targetTransport)
                && canRemoteUnlock(peer: targetTransport.peerCertificate)
                && !agentAccess.isAgentDriving(for: tid)
                && agentAccess.admit(transportID: tid, agentInput: false) == nil
                && !isUnlockNotificationPendingClear
                && Self.screenIsLocked
                && !isSessionOffScreenNow
                && TextFocusWatch.lockScreenFieldSignal() != nil
        }
        let units = UnsafeMutableBufferPointer<UInt16>.allocate(capacity: UnlockState.maxPasswordBytes)
        defer {
            if let base = units.baseAddress {
                let byteLen = units.count * MemoryLayout<UInt16>.stride
                _ = memset_s(base, byteLen, 0, byteLen)
            }
            units.deallocate()
        }
        let unitCount: Int? = secret.withUnsafeBytes { raw in
            UnlockPasswordValidation.transcodeUTF16(utf8: raw, into: units)
        }
        guard let unitCount, unitCount > 0, let unitBase = units.baseAddress else {
            return .nothingTyped(reason: "invalid password text")
        }

        // Pre-build every CGEvent before posting anything so a construction
        // failure never submits a partial password or omits Return.
        var chunkPairs: [(down: CGEvent, up: CGEvent)] = []
        var i = 0
        while i < unitCount {
            var end = min(i + 20, unitCount)
            if end < unitCount, UTF16.isTrailSurrogate(units[end]) { end -= 1 }
            let len = end - i
            guard len > 0 else { return .nothingTyped(reason: "invalid UTF-16 chunk boundary") }
            guard let down = CGEvent(keyboardEventSource: unlockKeySource, virtualKey: 0, keyDown: true),
                  let up = CGEvent(keyboardEventSource: unlockKeySource, virtualKey: 0, keyDown: false) else {
                return .nothingTyped(reason: "failed to construct keyboard event")
            }
            down.flags = []
            up.flags = []
            down.keyboardSetUnicodeString(stringLength: len, unicodeString: unitBase + i)
            up.keyboardSetUnicodeString(stringLength: len, unicodeString: unitBase + i)
            chunkPairs.append((down, up))
            i = end
        }
        guard let returnDown = CGEvent(keyboardEventSource: unlockKeySource, virtualKey: 36, keyDown: true),
              let returnUp = CGEvent(keyboardEventSource: unlockKeySource, virtualKey: 36, keyDown: false) else {
            return .nothingTyped(reason: "failed to construct Return event")
        }
        returnDown.flags = []
        returnUp.flags = []

        var postedAny = false
        for pair in chunkPairs {
            guard stillAuthorizedAndLocked() else {
                return postedAny ? .typedWithoutReturn : .nothingTyped(reason: "lock screen or authorization state changed before typing")
            }
            pair.down.post(tap: .cghidEventTap)
            pair.up.post(tap: .cghidEventTap)
            postedAny = true
        }
        guard stillAuthorizedAndLocked() else {
            return .typedWithoutReturn
        }
        returnDown.post(tap: .cghidEventTap)
        returnUp.post(tap: .cghidEventTap)
        return .typed
    }

    /// Main thread: drops any pending unlock request, wipes its `SecretBytes`
    /// in place with `memset_s`, releases any wake assertion and the in-flight
    /// slot, and optionally replies with `replyState`.
    private func cancelPendingUnlock(replyState: UInt8? = nil) {
        let target = pendingUnlockTransport
        let hadPending = pendingUnlockSecret != nil
        unlockGateTimer?.cancel()
        unlockGateTimer = nil
        unlockGate = nil
        unlockFieldSignal = nil
        pendingUnlockTransport = nil
        pendingUnlockSecret?.wipe()
        pendingUnlockSecret = nil
        if unlockWakeAssertion != 0 {
            IOPMAssertionRelease(unlockWakeAssertion)
            unlockWakeAssertion = 0
        }
        if hadPending {
            releaseUnlockSlot()
        }
        if let state = replyState, hadPending, let target {
            replyUnlock(state, to: target)
        }
    }

    /// Accessibility (TCC) is required for CGEventPost. Checked SILENTLY
    /// (AXIsProcessTrusted, never the prompting variant) so no system dialog
    /// pops on the first stray event — instead, once per session, log it and
    /// tell the app, which shows the setup window (asking happens there).
    /// Injection no-ops until granted, then works without a relaunch.
    private func ensureAccessibility() -> Bool {
        if AXIsProcessTrusted() { return true }
        let shouldWarn = lockStateLock.withLock { () -> Bool in
            guard !warnedNoAccessibility else { return false }
            warnedNoAccessibility = true
            return true
        }
        if shouldWarn {
            onStatus("remote input needs Device Control and Data Access — allow Glass Act Host in System Settings › Privacy & Security")
            DispatchQueue.main.async { [weak self] in self?.onPermissionProblem() }
        }
        return false
    }

    /// Main thread. Apply a viewer RESIZE request, then reset the session —
    /// the viewer's auto-reconnect lands on a fresh HELLO with new geometry.
    private func applyResize(mode requestedMode: Int, widthPoints: Int, heightPoints: Int, scale: Int,
                             for targetTransport: QUICTransport) {
        guard isLiveSession(targetTransport) else { return }
        if singleWindowID != 0 {
            geometrySettled = true
            onStatus("resize: ignored while sharing a single window — re-offering final")
            reofferGeometryFinal(for: targetTransport)
            return
        }
        var mode = requestedMode
        if (mode == Int(GeometryMode.clientResolution) || mode == Int(GeometryMode.virtualDisplay)),
           let denial = agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) {
            onStatus("geometry mode \(mode) refused (\(denial.reason)) — native instead")
            mode = Int(GeometryMode.native)
        }
        geometrySettled = true // whatever happens, the next HELLO is final
        if mode != Int(GeometryMode.scale) { lastScaleRequest = nil }
        guard isRunning else { onStatus("resize: ignored (not running)"); return }
        guard lastFilter != nil else { onStatus("resize: ignored (no capture filter)"); return }
        if mode == Int(GeometryMode.virtualDisplay) {
            applyVirtualDisplay(widthPoints: widthPoints, heightPoints: heightPoints, scale: scale,
                                for: targetTransport)
            return
        }
        if virtualDisplay != nil {
            // Back to the physical display first; its mode list and bounds
            // settle a moment after the virtual display goes away.
            tearDownVirtualDisplay()
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self, weak targetTransport] in
                guard let self, let targetTransport, self.isLiveSession(targetTransport) else { return }
                self.applyResize(mode: mode, widthPoints: widthPoints, heightPoints: heightPoints, scale: scale,
                                 for: targetTransport)
            }
            return
        }
        if mode == 3 {
            // Explicit native: undo any display switch / capture downscale.
            restoreDisplayMode()
            captureModified = false
            let display = physicalDisplay
            let bounds = CGDisplayBounds(display)
            onStatus("resize: restored to native")
            if let m = CGDisplayCopyDisplayMode(display) {
                restartCapture(pixelWidth: m.pixelWidth, pixelHeight: m.pixelHeight,
                               pointScale: CGFloat(m.pixelWidth) / bounds.width,
                               inSession: true)
            } else {
                reofferGeometryFinal(for: targetTransport)
            }
            return
        }
        captureModified = true // a display switch or a capture downscale
        let display = physicalDisplay
        if mode == 1 {
            // "Client Resolution": switch the host display to the viewer's
            // logical size (prefer a HiDPI mode at its backing factor).
            guard let modes = CGDisplayCopyAllDisplayModes(
                display, [kCGDisplayShowDuplicateLowResolutionModes: true] as CFDictionary)
                as? [CGDisplayMode] else {
                onStatus("resize: no display modes")
                reofferGeometryFinal(for: targetTransport)
                return
            }
            // The viewer's panel geometry (e.g. a MacBook's 3:2-ish 1470×956)
            // rarely exists in a monitor's mode list — pick the LARGEST host
            // mode fitting WITHIN the viewer's logical size (the viewer then
            // shows it near-1:1, letterboxed by the aspect difference),
            // preferring HiDPI at the viewer's backing factor.
            let fitting = modes.filter { $0.width <= widthPoints && $0.height <= heightPoints
                && $0.isUsableForDesktopGUI() }
            let pick = fitting.max { a, b in
                let areaA = a.width * a.height, areaB = b.width * b.height
                if areaA != areaB { return areaA < areaB }
                return a.pixelWidth < b.pixelWidth // prefer HiDPI at equal size
            }
            guard let target = pick else {
                onStatus("resize: no mode fits \(widthPoints)×\(heightPoints) — staying native")
                reofferGeometryFinal(for: targetTransport)
                return
            }
            // Requested mode is what we're already capturing (the loopback /
            // same-geometry case): no display switch, no capture rebuild —
            // just finalize the handshake on the live connection.
            // The DISPLAY must be in that mode too, not just the capture at
            // that size: if macOS reverted the display to native (as it can
            // between two quick reconnects), a 2880×1620 capture of the
            // native 5120 display would match here and skip the switch — the
            // viewer would get the whole host desktop scaled down, not
            // Client Resolution.
            let current = CGDisplayCopyDisplayMode(display)
            if target.pixelWidth == captureWidth && target.pixelHeight == captureHeight
                && current?.width == target.width && current?.height == target.height {
                // Still switched if this is a kept Client Resolution (a
                // reconnect behind the lock): restore must stay armed.
                captureModified = originalDisplayMode != nil
                onStatus("resize: already at \(target.width)×\(target.height) — re-offering final")
                reofferGeometryFinal(for: targetTransport)
                return
            }
            onStatus("resize: best fit \(target.width)×\(target.height) (\(target.pixelWidth)×\(target.pixelHeight) px)")
            if originalDisplayMode == nil {
                originalDisplayMode = CGDisplayCopyDisplayMode(display)
            }
            let switched = setDisplayMode(target, on: display)
            appliedDisplaySize = switched ? (target.width, target.height) : nil
            appliedDisplayMode = switched ? target : nil
            let pw = target.pixelWidth
            let ph = target.pixelHeight
            // Report what the display IS, not what was asked: macOS refuses
            // a mode change at the lock screen. (Input mapping measures the
            // live display either way — see mappingScale.)
            let now = CGDisplayBounds(display)
            if switched && Int(now.width) == target.width {
                onStatus("resize: host display → \(target.width)×\(target.height) (\(pw)×\(ph) px)")
            } else {
                onStatus("resize: display switch to \(target.width)×\(target.height) refused — display stays "
                         + "\(Int(now.width))×\(Int(now.height)), capture scaled to \(pw)×\(ph) px")
            }
            restartCapture(pixelWidth: pw, pixelHeight: ph,
                           pointScale: CGFloat(pw) / max(1, now.width),
                           inSession: true)
        } else {
            // "Scale": display stays native; capture downsamples to the
            // viewer's pixel size — ASPECT-FIT of the host content, not a
            // stretch (a 16:9 host into a 3:2 viewer request).
            let bounds = CGDisplayBounds(display)
            lastScaleRequest = (widthPoints, heightPoints, scale)
            let (pw, ph) = CaptureGeometry.scaledSize(of: bounds.size, toFit: (widthPoints, heightPoints, scale),
                                                      maxPixelsPerPoint: Self.pixelsPerPoint(display))
            if pw == captureWidth && ph == captureHeight {
                // Still downscaled vs the display (a reconnect within the
                // grace): restore must stay armed.
                captureModified = CGDisplayCopyDisplayMode(display).map { $0.pixelWidth != pw } ?? false
                onStatus("resize: capture already \(pw)×\(ph) — re-offering final")
                reofferGeometryFinal(for: targetTransport)
                return
            }
            onStatus("resize: capture scaled → \(pw)×\(ph) px (display native)")
            restartCapture(pixelWidth: pw, pixelHeight: ph,
                           pointScale: CGFloat(pw) / bounds.width,
                           inSession: true)
        }
    }

    /// Main thread. Rebuild the SCK stream at a new output size and reset
    /// the session so the next HELLO carries the new dimensions.
    /// `atRung`: this is auto-scale's own halving (the size is already half).
    @discardableResult
    private func restartCapture(pixelWidth: Int, pixelHeight: Int, pointScale: CGFloat,
                                origin: CGPoint? = nil, inSession: Bool = false, atRung: Bool = false) -> Bool {
        guard isRunning, let filter = lastFilter else { return false }
        var (pixelWidth, pixelHeight, pointScale) = (pixelWidth, pixelHeight, pointScale)
        // Auto-scale's rung holds through the Viewer's geometry changes: a resize while the
        // capture is halved is captured halved too, and the size the rung comes back to
        // follows it. Before, the resize's full-size capture undid the rung while it stayed
        // latched, so it could never come down again (#165: down at 21:00:00, back to 2x a
        // second later on the Viewer's next geometry request).
        if autoScaledDown, !atRung, singleWindowID == 0 {
            autoScaleFull = (pixelWidth, pixelHeight, pointScale)
            captureModified = true
            let full = pixelWidth * pixelHeight
            encodeQueue.async { [weak self] in
                if let self, self.autoScaleRecovery != nil { self.autoScaleRecovery?.pixels = full }
            }
            (pixelWidth, pixelHeight, pointScale) = ((pixelWidth / 2) & ~1, (pixelHeight / 2) & ~1, pointScale / 2)
        }
        let size = CaptureGeometry.clamp(pixelWidth, pixelHeight)
        (pixelWidth, pixelHeight) = (size.w, size.h)
        pixelScale = pointScale * size.factor
        contentOrigin = origin ?? CGDisplayBounds(physicalDisplay).origin
        captureWidth = pixelWidth
        captureHeight = pixelHeight
        guard capture.restart(filter: filter, width: pixelWidth, height: pixelHeight) else { return false }
        encodeQueue.async { [weak self] in
            guard let self else { return }
            self.lastFrame = nil
            if inSession {
                // In-session geometry change (§4.10): swap the engine on the
                // live connection — re-HELLO the viewer at the new size, no
                // QUIC reconnect. New-dim frames from the fresh SCStream feed
                // the new engine; old-dim stragglers are dropped by drain()'s
                // grid guard.
                self.reconfigureEngineInSession(width: pixelWidth, height: pixelHeight)
            } else {
                self.engine = nil
                DispatchQueue.main.async { self.server?.resetSession() }
            }
        }
        return true
    }

    /// A geometry request must always end with a re-offered HELLO — even a
    /// refused one — or the handshake wedges (the host is holding pixels).
    /// The re-offer carries geometryFinal on the SAME connection, so the
    /// viewer proceeds at the current dims with no reconnect blink.
    private func reofferGeometryFinal(for targetTransport: QUICTransport) {
        encodeQueue.async { [weak self, weak targetTransport] in
            guard let self else { return }
            HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                       deliveredBy: targetTransport)?.reofferHelloFinal(nowUS: MonotonicClock.nowUS)
        }
    }

    // MARK: - Single-window mode

    /// Viewer picked (main thread). id 0 = "show me the list"; a real id swaps
    /// the capture filter to that one window.
    private func handleWindowSelect(_ id: UInt32, for targetTransport: QUICTransport) {
        guard isRunning, isLiveSession(targetTransport) else { return }
        let tid = ObjectIdentifier(targetTransport)
        if id == 0, let denial = agentAccess.admitShare(transportID: tid) {
            agentAudit.denied("window list", denial.reason)
            encodeQueue.async { [weak self, weak targetTransport] in
                guard let self else { return }
                HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                           deliveredBy: targetTransport)?.sendWindowList([])
            }
            return
        }
        if id != 0, let denial = agentAccess.admitShare(transportID: tid) {
            agentAudit.denied("window select", denial.reason)
            return
        }
        refreshScreenLockState()
        if isScreenLockedNow || isSessionOffScreenNow {
            enumeratedWindows.removeAll { $0.windowID != singleWindowID }
            if id == 0 {
                onStatus("window list refused: the screen is locked or off console")
                encodeQueue.async { [weak self, weak targetTransport] in
                    guard let self else { return }
                    HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                               deliveredBy: targetTransport)?.sendWindowList([])
                }
            } else {
                onStatus("window select \(id) refused: the screen is locked or off console")
            }
            return
        }
        if id == 0 {
            enumerateAndSendWindows(for: targetTransport)
        } else if let window = enumeratedWindows.first(where: { $0.windowID == id }) {
            captureWindow(window)
        } else {
            onStatus("window \(id) not found — re-enumerating")
            enumerateAndSendWindows(for: targetTransport)
        }
    }

    /// Enumerate on-screen app windows (needs Screen Recording), grab a small
    /// thumbnail each, and push the list to the viewer's picker. Best-effort:
    /// a window whose thumbnail fails ships with no image, still pickable by
    /// name.
    private func enumerateAndSendWindows(for targetTransport: QUICTransport) {
        if isScreenLockedNow || isSessionOffScreenNow {
            enumeratedWindows.removeAll { $0.windowID != singleWindowID }
            onStatus("window list refused: the screen is locked or off console")
            encodeQueue.async { [weak self, weak targetTransport] in
                guard let self else { return }
                HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                           deliveredBy: targetTransport)?.sendWindowList([])
            }
            return
        }
        guard CGPreflightScreenCaptureAccess() else {
            // Not granted (and a grant takes effect on relaunch). Send an
            // empty list so the viewer's picker gives feedback instead of
            // hanging on "loading…", and show setup here.
            onStatus("single-window needs Screen Recording — grant Glass Act in System Settings › Privacy, then reconnect")
            onPermissionProblem()
            encodeQueue.async { [weak self, weak targetTransport] in
                guard let self else { return }
                HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                           deliveredBy: targetTransport)?.sendWindowList([])
            }
            return
        }
        Task {
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(
                    true, onScreenWindowsOnly: false)
                guard !self.isScreenLockedNow, !self.isSessionOffScreenNow else {
                    await MainActor.run {
                        guard self.isLiveSession(targetTransport) else { return }
                        self.enumeratedWindows.removeAll { $0.windowID != self.singleWindowID }
                        self.refreshScreenLockState()
                    }
                    self.onStatus("window list discarded: screen locked or off console during enumeration")
                    self.encodeQueue.async {
                        HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                                   deliveredBy: targetTransport)?.sendWindowList([])
                    }
                    return
                }
                let ownPID = ProcessInfo.processInfo.processIdentifier
                let candidates = content.windows.filter { w in
                    guard let app = w.owningApplication else { return false }
                    if app.processID == ownPID { return false } // never share ourselves
                    // Layer 0 = real app windows. Everything else is system
                    // chrome — Dock, menu bar, Control Center, overlays.
                    guard w.windowLayer == 0 else { return false }
                    guard w.frame.width >= 80 && w.frame.height >= 80 else { return false }
                    // Off-screen windows (hidden apps, minimized, other
                    // Spaces) are shareable too — but only titled ones;
                    // untitled off-screen windows are app plumbing.
                    return w.isOnScreen || !(w.title ?? "").isEmpty
                }.sorted {
                    if $0.isOnScreen != $1.isOnScreen { return $0.isOnScreen }
                    return $0.frame.width * $0.frame.height > $1.frame.width * $1.frame.height
                }
                let capped = Array(candidates.prefix(24)) // bounds the TLV under maxBodyLength
                var wire: [WireWindow] = []
                wire.reserveCapacity(capped.count)
                for w in capped {
                    guard !self.isScreenLockedNow, !self.isSessionOffScreenNow else { break }
                    let thumb = (try? await self.thumbnail(for: w)) ?? nil
                    wire.append(WireWindow(
                        windowID: w.windowID,
                        appName: w.owningApplication?.applicationName ?? "",
                        title: w.title ?? "",
                        thumbFormat: thumb?.format ?? WindowThumbFormat.none,
                        thumbWidth: UInt16(clamping: thumb?.width ?? 0),
                        thumbHeight: UInt16(clamping: thumb?.height ?? 0),
                        thumb: thumb?.bytes ?? []))
                }
                let boxed = UnsafeSendableBox(capped)
                enum Outcome { case send, locked, denied, stale }
                let tid = ObjectIdentifier(targetTransport)
                let outcome = await MainActor.run { () -> Outcome in
                    guard self.isLiveSession(targetTransport) else { return .stale }
                    self.refreshScreenLockState()
                    guard self.isRunning, !self.isScreenLockedNow, !self.isSessionOffScreenNow else {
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
                    self.onStatus("window list discarded: screen locked or off console during enumeration")
                    self.encodeQueue.async {
                        HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                                   deliveredBy: targetTransport)?.sendWindowList([])
                    }
                    return
                case .denied:
                    self.onStatus("window list discarded: session no longer permitted to list windows")
                    self.encodeQueue.async {
                        HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                                   deliveredBy: targetTransport)?.sendWindowList([])
                    }
                    return
                case .send:
                    self.encodeQueue.async { [wire] in
                        guard let live = HostControlDelivery.engine(current: self.engine,
                                                                    sessionTransport: self.sessionTransport,
                                                                    deliveredBy: targetTransport),
                              !self.isScreenLockedNow,
                              !self.isSessionOffScreenNow,
                              self.agentAccess.admitShare(transportID: tid) == nil else { return }
                        live.sendWindowList(wire)
                    }
                    self.onStatus("sent \(wire.count) windows to viewer")
                }
            } catch {
                self.onStatus("window enumeration failed: \(error.localizedDescription)")
            }
        }
    }

    /// A one-shot small thumbnail for a window, encoded as WebP (preferred) or
    /// AVIF — both decode via NSImage on the viewer. Format is advisory only.
    private func thumbnail(for window: SCWindow) async throws
        -> (format: UInt8, width: Int, height: Int, bytes: [UInt8])? {
        let fw = max(window.frame.width, 1), fh = max(window.frame.height, 1)
        let f = min(320.0 / fw, 200.0 / fh, 1.0)
        let tw = max(2, Int(fw * f)) & ~1
        let th = max(2, Int(fh * f)) & ~1
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let config = SCStreamConfiguration()
        config.width = tw
        config.height = th
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.colorSpaceName = CGColorSpace.sRGB
        config.showsCursor = false
        let cg = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
        guard let encoded = Self.encodeThumbnail(cg) else { return nil }
        return (encoded.format, cg.width, cg.height, encoded.bytes)
    }

    /// Encode a CGImage as a lossy WebP still using `rust/webp` via `WebPTile` (ImageIO is
    /// decode-only for WebP on macOS, and its AVIF writer isn't universal).
    private static func encodeWebP(_ image: CGImage, quality: Float) -> [UInt8]? {
        let w = image.width, h = image.height
        guard w > 0, h > 0 else { return nil }
        let bpr = w * 4
        var bgra = [UInt8](repeating: 0, count: bpr * h)
        let drew = bgra.withUnsafeMutableBytes { ptr -> Bool in
            guard let base = ptr.baseAddress,
                  let ctx = CGContext(
                    data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: bpr,
                    space: CGColorSpace(name: CGColorSpace.sRGB)!,
                    bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
                        | CGBitmapInfo.byteOrder32Little.rawValue)
            else { return false }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drew else { return nil }
        return bgra.withUnsafeBytes { buf in
            WebPTile.encodeLossyBytes(src: buf, width: w, height: h, bytesPerRow: bpr, quality: quality)
        }
    }

    private static func encodeThumbnail(_ image: CGImage) -> (format: UInt8, bytes: [UInt8])? {
        guard let bytes = encodeWebP(image, quality: 70) else { return nil }
        return (WindowThumbFormat.webpLossy, bytes)
    }

    // MARK: - Display choice (§4.10)

    /// Main thread. DISPLAY_SELECT: 0 sends the list; any other shares that display, in session
    /// (re-HELLO, no reconnect), puts the pointer on it, and answers with DISPLAY_SELECTED once the
    /// new session runs, or a refusal at once. Picks are for a whole physical display, at its own
    /// pixels or Scale: a virtual display mirrors every display into one, so there's nothing to
    /// pick, and Client Resolution has switched the shared display's own mode.
    private func handleDisplaySelect(_ id: UInt32, pointer asked: CGPoint?,
                                     for targetTransport: QUICTransport) {
        guard isLiveSession(targetTransport) else { return }
        let tid = ObjectIdentifier(targetTransport)
        func refuse(_ status: WireDisplaySelection.Status, _ why: String) {
            let shown = physicalDisplay, b = CGDisplayBounds(shown)
            let answer = WireDisplaySelection(requestedID: id, status: status, displayID: shown,
                                              x: Int32(b.minX), y: Int32(b.minY),
                                              width: UInt16(clamping: Int(b.width)), height: UInt16(clamping: Int(b.height)),
                                              pictureWidth: UInt16(clamping: captureWidth),
                                              pictureHeight: UInt16(clamping: captureHeight))
            onStatus("display pick \(id) refused: \(why)")
            encodeQueue.async { [weak self, weak targetTransport] in
                guard let self else { return }
                HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                           deliveredBy: targetTransport)?.sendDisplaySelected(answer)
            }
        }
        if let denial = agentAccess.admitShare(transportID: tid) {
            agentAudit.denied(id == 0 ? "display list" : "display select", denial.reason)
            if id == 0 {
                encodeQueue.async { [weak self, weak targetTransport] in
                    guard let self else { return }
                    HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                               deliveredBy: targetTransport)?.sendDisplayList([])
                }
            } else {
                refuse(.notOffered, denial.reason)
            }
            return
        }
        if id == 0 {
            if singleWindowID != 0 {
                encodeQueue.async { [weak self, weak targetTransport] in
                    guard let self else { return }
                    HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                               deliveredBy: targetTransport)?.sendDisplayList([])
                }
                return
            }
            viewerWantsDisplayList = true
            if isScreenLockedNow || isSessionOffScreenNow {
                encodeQueue.async { [weak self, weak targetTransport] in
                    guard let self else { return }
                    HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                               deliveredBy: targetTransport)?.sendDisplayList([])
                }
                return
            }
            sendDisplayList(for: targetTransport)
            return
        }
        if agentAccess.isAgentDriving(for: tid), isScreenLockedNow || isSessionOffScreenNow {
            agentAudit.denied("display select", "agents cannot switch displays while the screen is locked or off console")
            refuse(.notNow, "agents cannot switch displays while the screen is locked or off console")
            return
        }
        guard isRunning, lastFilter != nil, singleWindowID == 0, !displaySwitchInProgress else {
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
            let content = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            await MainActor.run {
                guard let self else { return }
                guard let targetTransport, self.isLiveSession(targetTransport) else {
                    self.displaySwitchInProgress = false
                    return
                }
                guard self.agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) == nil else {
                    self.displaySwitchInProgress = false
                    refuse(.notOffered, "session no longer permitted to switch displays")
                    return
                }
                if self.agentAccess.isAgentDriving(for: tid), self.isScreenLockedNow || self.isSessionOffScreenNow {
                    self.displaySwitchInProgress = false
                    self.agentAudit.denied("display select", "agents cannot switch displays while the screen is locked or off console")
                    refuse(.notNow, "agents cannot switch displays while the screen is locked or off console")
                    return
                }
                let offered = (content?.displays ?? []).map(\.displayID)
                guard self.isRunning, self.singleWindowID == 0,
                      DisplayChoice.displayToShare(requested: id, offered: offered, fallback: 0) == id,
                      let display = content?.displays.first(where: { $0.displayID == id }) else {
                    self.displaySwitchInProgress = false
                    refuse(.notOffered, "display \(id) isn't offered (offered: \(offered))")
                    return
                }
                self.switchDisplay(to: display, requested: id, pointer: asked, for: targetTransport)
            }
        }
    }

    /// encodeQueue. Live permission + lock/off-console guard before posting a
    /// synthetic pointer move/drag for a display pick.
    private func canPlacePointer(for transportID: ObjectIdentifier) -> Bool {
        let isAgent = agentAccess.isAgentDriving(for: transportID)
        if isAgent && (isScreenLockedNow || isSessionOffScreenNow) { return false }
        return agentAccess.admit(transportID: transportID, agentInput: isAgent) == nil
    }

    /// Main thread.
    private func switchDisplay(to display: SCDisplay, requested id: UInt32, pointer asked: CGPoint?,
                               for targetTransport: QUICTransport) {
        guard isLiveSession(targetTransport) else {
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
            WireDisplaySelection(requestedID: id, status: .ok, displayID: did, x: Int32(bounds.minX), y: Int32(bounds.minY),
                                 width: UInt16(clamping: Int(bounds.width)), height: UInt16(clamping: Int(bounds.height)),
                                 pictureWidth: UInt16(clamping: captureWidth), pictureHeight: UInt16(clamping: captureHeight),
                                 pointerPlaced: pointerPlaced, pointerX: Int32(placed.x.rounded()), pointerY: Int32(placed.y.rounded()))
        }
        if did == physicalDisplay {
            // Already shown: the pointer moves (if live input rules permit), and the answer goes now.
            let okAnswer = answer(pointerPlaced: true)
            let refusedAnswer = WireDisplaySelection(requestedID: id, status: .notNow, displayID: did,
                                                     x: Int32(bounds.minX), y: Int32(bounds.minY),
                                                     width: UInt16(clamping: Int(bounds.width)),
                                                     height: UInt16(clamping: Int(bounds.height)),
                                                     pictureWidth: UInt16(clamping: captureWidth),
                                                     pictureHeight: UInt16(clamping: captureHeight))
            let notOfferedAnswer = WireDisplaySelection(requestedID: id, status: .notOffered, displayID: did,
                                                        x: Int32(bounds.minX), y: Int32(bounds.minY),
                                                        width: UInt16(clamping: Int(bounds.width)),
                                                        height: UInt16(clamping: Int(bounds.height)),
                                                        pictureWidth: UInt16(clamping: captureWidth),
                                                        pictureHeight: UInt16(clamping: captureHeight))
            encodeQueue.async { [weak self, weak targetTransport] in
                guard let self,
                      let live = HostControlDelivery.engine(current: self.engine,
                                                            sessionTransport: self.sessionTransport,
                                                            deliveredBy: targetTransport) else { return }
                guard self.agentAccess.admitShare(transportID: tid) == nil else {
                    live.sendDisplaySelected(notOfferedAnswer)
                    return
                }
                guard self.canPlacePointer(for: tid) else {
                    self.agentAudit.denied("display select", "pointer placement denied")
                    live.sendDisplaySelected(refusedAnswer)
                    return
                }
                self.placePointer(at: point)
                live.sendDisplaySelected(okAnswer)
            }
            displaySwitchInProgress = false
            return
        }
        let previous = (filter: lastFilter, display: sharedDisplayID)
        lastFilter = SCContentFilter(display: display, excludingWindows: [])
        sharedDisplayID = did
        // The size: Scale fits this display into the viewer's request; else its own pixels. A
        // halved capture (auto-scale's rung) stays halved: `restartCapture` keeps the rung.
        var (pw, ph) = (Int(bounds.width), Int(bounds.height))
        if let request = lastScaleRequest {
            (pw, ph) = CaptureGeometry.scaledSize(of: bounds.size, toFit: request,
                                                  maxPixelsPerPoint: Self.pixelsPerPoint(did))
        } else if let mode = CGDisplayCopyDisplayMode(did) {
            (pw, ph) = (mode.pixelWidth, mode.pixelHeight)
        }
        onStatus("display pick \(id): sharing display \(did) at \(Int(bounds.minX)),\(Int(bounds.minY)) "
                 + "\(Int(bounds.width))×\(Int(bounds.height)) pt")
        guard restartCapture(pixelWidth: pw, pixelHeight: ph, pointScale: CGFloat(pw) / max(1, bounds.width),
                             origin: bounds.origin, inSession: true) else {
            lastFilter = previous.filter
            sharedDisplayID = previous.display
            displaySwitchInProgress = false
            let failed = WireDisplaySelection(requestedID: id, status: .failed, displayID: physicalDisplay)
            encodeQueue.async { [weak self, weak targetTransport] in
                guard let self else { return }
                HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                           deliveredBy: targetTransport)?.sendDisplaySelected(failed)
            }
            if isLiveSession(targetTransport) {
                disconnectViewer(status: "display pick \(id): the capture couldn't be rebuilt — viewer disconnected")
            }
            return
        }
        // (queued after restartCapture's engine swap: the pointer, then the answer for the
        // rebuilt session once its re-HELLO is answered)
        let placedAnswer = answer(pointerPlaced: true)
        let unplacedAnswer = answer(pointerPlaced: false)
        encodeQueue.async { [weak self, weak targetTransport] in
            guard let self else { return }
            defer { DispatchQueue.main.async { self.displaySwitchInProgress = false } }
            guard HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                             deliveredBy: targetTransport) != nil else { return }
            let shareAllowed = self.agentAccess.admitShare(transportID: tid) == nil
            let mayPlace = shareAllowed && self.canPlacePointer(for: tid)
            if mayPlace {
                self.placePointer(at: point)
            } else {
                self.agentAudit.denied("display select", "pointer placement denied after display switch")
            }
            // Capture already moved to `did` on main; report the live `.ok` state
            // honestly (with `pointerPlaced: false` if permission dropped in flight)
            // and only push a fresh display list when share access still permits it.
            self.pendingDisplaySelected = mayPlace ? placedAnswer : unplacedAnswer
            if shareAllowed {
                self.pendingDisplayListAfterSwitch = true
            }
        }
    }

    /// encodeQueue. Puts the pointer at `point` (global points) after a display pick: a drag
    /// if the viewer holds a button, so a drag can carry a window to the other display.
    private func placePointer(at point: CGPoint) {
        guard AXIsProcessTrusted() else { return }
        if mouseButtonsDown != 0 {
            let (type, button) = draggedTypeForHeldButton()
            post(mouse: type, at: point, button: button, clickState: heldClickState)
        } else {
            post(mouse: .mouseMoved, at: point, button: .left)
        }
    }

    /// Overview snapshots (§4.10): at most one snapshot round in flight at a time.
    private var snapshotInFlight = false

    /// Main thread. DISPLAY_SNAPSHOT (0x66): a lossy WebP still of every offered physical display
    /// (long side clamped to 64–960 px), encoded with `rust/webp` so every macOS 14.4+ works
    /// without touching the Mac's resolution. Refused while locked or in single-window mode.
    private func sendDisplaySnapshots(maxSide: Int, transport: QUICTransport?) {
        guard let transport, isLiveSession(transport),
              !snapshotInFlight, singleWindowID == 0, !isScreenLockedNow, !isSessionOffScreenNow else { return }
        let tid = ObjectIdentifier(transport)
        guard agentAccess.admitShare(transportID: tid) == nil else { return }
        snapshotInFlight = true
        let own = virtualDisplay?.displayID
        let side = CGFloat(min(max(maxSide, 64), 960))
        Task {
            defer { DispatchQueue.main.async { self.snapshotInFlight = false } }
            guard let content = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            else { return }
            var total = 0, sent = 0
            for d in content.displays.prefix(16) where d.displayID != own {
                guard !self.isScreenLockedNow,
                      !self.isSessionOffScreenNow,
                      self.currentSingleWindowID == 0,
                      self.agentAccess.admitShare(transportID: tid) == nil else { break }
                let fw = max(CGFloat(d.width), 1), fh = max(CGFloat(d.height), 1)
                let f = min(side / max(fw, fh), 1.0)
                let config = SCStreamConfiguration()
                config.width = max(2, Int(fw * f)) & ~1
                config.height = max(2, Int(fh * f)) & ~1
                config.pixelFormat = kCVPixelFormatType_32BGRA
                config.colorSpaceName = CGColorSpace.sRGB
                config.showsCursor = false
                guard let cg = try? await SCScreenshotManager.captureImage(
                        contentFilter: SCContentFilter(display: d, excludingWindows: []), configuration: config),
                      let bytes = Self.encodeWebP(cg, quality: 65),
                      bytes.count <= Int(ControlMessage.maxBodyLength) - 16
                else { continue }
                let snap = WireDisplaySnapshot(displayID: d.displayID, format: WindowThumbFormat.webpLossy,
                                               width: UInt16(clamping: cg.width), height: UInt16(clamping: cg.height),
                                               bytes: bytes)
                total += bytes.count
                sent += 1
                self.encodeQueue.async {
                    guard let live = HostControlDelivery.engine(current: self.engine,
                                                                sessionTransport: self.sessionTransport,
                                                                deliveredBy: transport),
                          !self.isScreenLockedNow,
                          !self.isSessionOffScreenNow,
                          self.currentSingleWindowID == 0,
                          self.agentAccess.admitShare(transportID: tid) == nil else { return }
                    live.sendDisplaySnapshot(snap)
                }
            }
            if sent > 0 {
                self.onStatus("sent display snapshots: \(sent) display(s), \(total) bytes (WebP)")
            }
        }
    }

    /// Main thread. DISPLAY_LIST: every display capture can see but the Host's own virtual
    /// one, with its place, size, scale and a small picture, the shown one marked.
    private func sendDisplayList(for targetTransport: QUICTransport) {
        guard isLiveSession(targetTransport),
              !isScreenLockedNow, !isSessionOffScreenNow, singleWindowID == 0 else { return }
        let tid = ObjectIdentifier(targetTransport)
        guard agentAccess.admitShare(transportID: tid) == nil else { return }
        let shown = physicalDisplay, main = CGMainDisplayID(), own = virtualDisplay?.displayID
        var names: [CGDirectDisplayID: String] = [:]
        for screen in NSScreen.screens {
            if let n = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber {
                names[CGDirectDisplayID(n.uint32Value)] = screen.localizedName
            }
        }
        Task {
            guard let content = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            else { return }
            var list: [WireDisplay] = []
            for d in content.displays.prefix(16) where d.displayID != own {
                guard !self.isScreenLockedNow,
                      !self.isSessionOffScreenNow,
                      self.currentSingleWindowID == 0,
                      self.agentAccess.admitShare(transportID: tid) == nil else { return }
                let id = d.displayID
                let b = CGDisplayBounds(id)
                let thumb = await Self.displayThumbnail(d)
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
            self.encodeQueue.async { [list] in
                guard let live = HostControlDelivery.engine(current: self.engine,
                                                            sessionTransport: self.sessionTransport,
                                                            deliveredBy: targetTransport),
                      !self.isScreenLockedNow,
                      !self.isSessionOffScreenNow,
                      self.currentSingleWindowID == 0,
                      self.agentAccess.admitShare(transportID: tid) == nil else { return }
                live.sendDisplayList(list)
            }
            self.onStatus("sent the viewer \(list.count) display(s): " + list.map {
                "\($0.displayID) \($0.width)×\($0.height) at \($0.x),\($0.y)\($0.isMain ? " main" : "")\($0.isShown ? " shown" : "")"
            }.joined(separator: "; "))
        }
    }

    /// A small still of a whole display (at most 320 × 200), as the window list's pictures.
    private static func displayThumbnail(_ display: SCDisplay) async -> (format: UInt8, width: Int, height: Int, bytes: [UInt8])? {
        let fw = max(CGFloat(display.width), 1), fh = max(CGFloat(display.height), 1)
        let f = min(320 / fw, 200 / fh, 1)
        let config = SCStreamConfiguration()
        config.width = max(2, Int(fw * f)) & ~1
        config.height = max(2, Int(fh * f)) & ~1
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.colorSpaceName = CGColorSpace.sRGB
        config.showsCursor = false
        guard let cg = try? await SCScreenshotManager.captureImage(
                contentFilter: SCContentFilter(display: display, excludingWindows: []), configuration: config),
              let encoded = encodeThumbnail(cg) else { return nil }
        return (encoded.format, cg.width, cg.height, encoded.bytes)
    }

    /// Swap the capture filter to a single window (main thread). Rebuilds the
    /// stream at the window's native pixel size and resets the session so the
    /// viewer re-HELLOs at the window dimensions and switches to its borderless
    /// presentation. `savedDisplayFilter` restores full-display on endSession.
    private func captureWindow(_ window: SCWindow) {
        guard !isScreenLockedNow, !isSessionOffScreenNow else {
            onStatus("window select \(window.windowID) refused: the screen is locked or off console")
            return
        }
        // Invalidate any pending virtual-display bring-up so its async
        // completion can never overwrite this single-window filter.
        virtualDisplayRequestGen &+= 1
        let filter = SCContentFilter(desktopIndependentWindow: window)
        if savedDisplayFilter == nil { savedDisplayFilter = lastFilter }
        singleWindowID = window.windowID
        textFocusWatch.refreshGateNow()
        // A hidden/minimized pick must surface the real window first: input
        // maps through SCREEN coordinates, so an off-screen window would
        // stream pixels while routing clicks to whatever sits under its
        // stale frame. Unhide/activate before AX resolution so the element
        // lookup and frame snapshot see the live window.
        if !window.isOnScreen, let pid = window.owningApplication?.processID,
           let app = NSRunningApplication(processIdentifier: pid) {
            app.unhide()
            app.activate(options: [])
        }
        // Cache the AX element + snapshot the original frame ONCE, before any
        // resize (for restoring it on disconnect and for reliable later drives).
        cacheSharedAXWindow(axWindow(for: window), for: window)
        if let ax = sharedAXWindow {
            if !window.isOnScreen {
                AXUIElementSetAttributeValue(ax, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
                AXUIElementPerformAction(ax, kAXRaiseAction as CFString)
            }
            originalWindowFrame = axFrame(ax)
        }
        let scale = CGFloat(filter.pointPixelScale)
        let pw = max(2, Int(filter.contentRect.width * scale)) & ~1
        let ph = max(2, Int(filter.contentRect.height * scale)) & ~1
        lastFilter = filter
        // Input/cursor map through the window's SCREEN origin. A desktop-
        // independent window filter's contentRect.origin is content-relative
        // (~0,0), which would send clicks to the screen corner and keep the
        // cursor out of frame — use the AX (or SCWindow) screen frame instead.
        let origin = originalWindowFrame?.origin ?? window.frame.origin
        onStatus("sharing window: \(window.owningApplication?.applicationName ?? "?") — \(window.title ?? "")")
        restartCapture(pixelWidth: pw, pixelHeight: ph, pointScale: scale,
                       origin: origin, inSession: true)
    }

    /// Viewer window-chrome action (main thread). Fullscreen/resize drive the
    /// real host window via Accessibility; endSession reverts to full display
    /// only when the live session still has permission to broaden capture.
    private func handleWindowControl(_ action: UInt8, width: Int, height: Int,
                                     for targetTransport: QUICTransport) {
        guard isLiveSession(targetTransport) else { return }
        let tid = ObjectIdentifier(targetTransport)
        if action == WindowAction.endSession {
            if let denial = agentAccess.admitShare(transportID: tid) {
                agentAudit.denied("window end-session", denial.reason)
                return
            }
            if agentAccess.isAgentDriving(for: tid) {
                if isScreenLockedNow || isSessionOffScreenNow {
                    agentAudit.denied("window end-session", "agents cannot broaden window capture while locked or off console")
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
        refreshScreenLockState()
        guard !isScreenLockedNow, !isSessionOffScreenNow else { return }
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

    private func revertToDisplay(reason: String = "returned to full display") {
        guard singleWindowID != 0 || savedDisplayFilter != nil else { return }
        restoreSharedWindowFrame() // put the host window back the way we found it
        singleWindowID = 0
        sharedAXWindow = nil
        originalWindowFrame = nil
        textFocusWatch.refreshGateNow()
        if let vd = virtualDisplay {
            savedDisplayFilter = nil
            onStatus(reason)
            if let active = transport, isLiveSession(active) {
                virtualDisplayRequestGen &+= 1
                shareVirtualDisplayWhenReady(vd, attempt: 0, generation: virtualDisplayRequestGen, for: active)
            } else if let fallback = physicalFilter {
                lastFilter = fallback
            }
            return
        }
        guard let display = savedDisplayFilter else {
            onStatus(reason)
            if isRunning { capture.retryNow() }
            return
        }
        savedDisplayFilter = nil
        lastFilter = display
        let scale = CGFloat(display.pointPixelScale)
        let pw = max(2, Int(display.contentRect.width * scale)) & ~1
        let ph = max(2, Int(display.contentRect.height * scale)) & ~1
        onStatus(reason)
        restartCapture(pixelWidth: pw, pixelHeight: ph, pointScale: scale,
                       origin: display.contentRect.origin, inSession: true)
    }

    /// Toggle the shared window's full-screen state via Accessibility, then
    /// re-capture at the settled geometry (fullscreen animates, so read the AX
    /// frame after a short delay). Best-effort — some windows have no
    /// AXFullScreen.
    private func toggleFullscreen(_ window: SCWindow) {
        guard ensureAccessibility(), let ax = sharedAX(for: window) else {
            onStatus("fullscreen: no accessible window"); return
        }
        var cur: AnyObject?
        let has = AXUIElementCopyAttributeValue(ax, "AXFullScreen" as CFString, &cur) == .success
        let target = !((cur as? Bool) ?? false)
        let r = AXUIElementSetAttributeValue(ax, "AXFullScreen" as CFString, target as CFTypeRef)
        onStatus(r == .success && has ? "window fullscreen → \(target)" : "window does not support fullscreen")
        let boxed = UnsafeSendableBox((window, ax))
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { [weak self] in
            self?.recaptureShared(boxed.value.0, ax: boxed.value.1)
        }
    }

    private func resizeHostWindow(_ window: SCWindow, toPoints size: CGSize) {
        guard size.width >= 1, size.height >= 1 else { return }
        guard ensureAccessibility() else {
            onStatus("resize needs Device Control and Data Access — allow Glass Act Host in System Settings › Privacy & Security"); return
        }
        guard let ax = sharedAX(for: window) else {
            onStatus("resize: couldn't locate the window via Accessibility"); return
        }
        var s = size
        guard let v = AXValueCreate(.cgSize, &s) else { return }
        AXUIElementSetAttributeValue(ax, kAXSizeAttribute as CFString, v)
        onStatus("window resize → \(Int(size.width))×\(Int(size.height)) pt")
        let boxed = UnsafeSendableBox((window, ax))
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { [weak self] in
            self?.recaptureShared(boxed.value.0, ax: boxed.value.1)
        }
    }

    /// Rebuild the window capture at the window's current AX geometry (after a
    /// fullscreen/resize) so the streamed pixels stay 1:1, not scaled into a
    /// stale output size.
    private func recaptureShared(_ window: SCWindow, ax: AXUIElement) {
        guard !isScreenLockedNow, singleWindowID == window.windowID, let f = axFrame(ax) else { return }
        let scale = CGFloat(SCContentFilter(desktopIndependentWindow: window).pointPixelScale)
        let pw = max(2, Int(f.size.width * scale)) & ~1
        let ph = max(2, Int(f.size.height * scale)) & ~1
        guard pw != captureWidth || ph != captureHeight else { return }
        restartCapture(pixelWidth: pw, pixelHeight: ph, pointScale: scale, origin: f.origin, inSession: true)
    }

    /// Cached AX element for the shared window (re-matches once if we didn't
    /// have Accessibility at pick time). AXUIElement refs stay valid for the
    /// window's lifetime, so caching survives resizes that stale the frame.
    private func sharedAX(for window: SCWindow) -> AXUIElement? {
        if sharedAXWindow == nil {
            cacheSharedAXWindow(axWindow(for: window), for: window)
            if originalWindowFrame == nil, let ax = sharedAXWindow { originalWindowFrame = axFrame(ax) }
        }
        return sharedAXWindow
    }

    /// Main thread: stores both the main-thread AX window reference and the
    /// thread-safe `PinnedWindow` snapshot used by single-window `UI_TREE_REQUEST`.
    private func cacheSharedAXWindow(_ ax: AXUIElement?, for window: SCWindow) {
        sharedAXWindow = ax
        let pinned: UITreeBuilder.PinnedWindow? = ax.flatMap { element in
            guard let pid = window.owningApplication?.processID else { return nil }
            let app = AXUIElementCreateApplication(pid)
            let name = window.owningApplication?.applicationName ?? ""
            return UITreeBuilder.PinnedWindow(windowID: window.windowID, app: app,
                                              window: element, appName: name)
        }
        lockStateLock.withLock { syncedSharedAXWindow = pinned }
    }

    /// Restore the shared window to the size/position it had before we
    /// resized it, on disconnect/endSession (mirrors the display-mode restore).
    private func restoreSharedWindowFrame() {
        guard let ax = sharedAXWindow, let frame = originalWindowFrame else { return }
        var pos = frame.origin
        var size = frame.size
        if let p = AXValueCreate(.cgPoint, &pos) {
            AXUIElementSetAttributeValue(ax, kAXPositionAttribute as CFString, p)
        }
        if let s = AXValueCreate(.cgSize, &size) {
            AXUIElementSetAttributeValue(ax, kAXSizeAttribute as CFString, s)
        }
        onStatus("restored window to \(Int(size.width))×\(Int(size.height)) pt")
        sharedAXWindow = nil
        originalWindowFrame = nil
    }

    /// Exact AX window match for an SCWindow: refreshes live window metadata
    /// by `CGWindowID` at pick time (never trusting a stale enumeration frame),
    /// checks all four frame edges within 2 pt, verifies any non-empty window
    /// title even for a sole match, and refuses ambiguous matches (`matches.count != 1`).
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
        var matches = axWindows.filter { candidate in
            guard let frame = axFrame(candidate) else { return false }
            return abs(frame.origin.x - target.origin.x) < 2
                && abs(frame.origin.y - target.origin.y) < 2
                && abs(frame.size.width - target.size.width) < 2
                && abs(frame.size.height - target.size.height) < 2
        }
        let expectedTitle = (info[kCGWindowName as String] as? String).flatMap { $0.isEmpty ? nil : $0 }
            ?? window.title.flatMap { $0.isEmpty ? nil : $0 }
        if let expectedTitle {
            matches = matches.filter { candidate in
                var t: AnyObject?
                return AXUIElementCopyAttributeValue(candidate, kAXTitleAttribute as CFString, &t) == .success
                    && (t as? String) == expectedTitle
            }
        }
        guard matches.count == 1 else { return nil }
        return matches.first
    }

    private func axFrame(_ ax: AXUIElement) -> CGRect? {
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

    /// A switched display restores 10 s after the last viewer leaves — the
    /// grace covers geometry-negotiation and flaky-radio reconnect cycles
    /// (an eager restore would undo the switch mid-handshake). Restoring
    /// also re-opens geometry negotiation for the next session.
    /// Main thread. Puts the display (or the shared window) back the way it
    /// was: at once when the viewer left on purpose (`clean`), else after a
    /// grace in which a dropped connection can come back.
    private func scheduleDisplayRestore(clean: Bool) {
        guard transport == nil, !viewerSessionLive else { return }
        // A closed shared window already cleared `singleWindowID` (nothing to
        // hold across a reconnect grace): restore the full-display filter now.
        let closedWindow = singleWindowID == 0 && savedDisplayFilter != nil
        let grace = (clean || closedWindow) ? 0 : 5
        // Single-window mode: after the grace (a transient reconnect cancels
        // it), put the shared window back to its original frame and revert
        // capture to the full display for the next session.
        if singleWindowID != 0 || originalWindowFrame != nil || savedDisplayFilter != nil {
            pendingDisplayRestore?.cancel()
            pendingDisplayRestore = nil
            let performRestore = { [weak self] in
                guard let self, self.transport == nil, !self.viewerSessionLive else { return }
                self.pendingDisplayRestore = nil
                self.restoreSharedWindowFrame()
                self.singleWindowID = 0
                if let display = self.savedDisplayFilter {
                    self.savedDisplayFilter = nil
                    if self.captureModified {
                        self.restoreToNative(status: "viewer gone — display/capture restored to native")
                        return
                    }
                    self.lastFilter = display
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
                onStatus(closedWindow ? "closed shared window — restoring full display" : "viewer gone — restoring window")
                performRestore()
            } else {
                onStatus("viewer gone — restoring window in \(grace)s")
                let work = DispatchWorkItem(block: performRestore)
                pendingDisplayRestore = work
                DispatchQueue.main.asyncAfter(deadline: .now() + Double(grace), execute: work)
            }
            return
        }
        // Restore after ANY geometry change — a display switch (Client
        // Resolution) OR a capture downscale (Scale). The latter leaves no
        // originalDisplayMode but still needs the capture rebuilt at native
        // (otherwise a Scale session leaves the capture at, say, 2940×1652
        // for the next Native session to inherit).
        guard captureModified else { return }
        pendingDisplayRestore?.cancel()
        pendingDisplayRestore = nil
        if grace == 0 {
            restoreToNative(status: "viewer gone — display/capture restored to native")
            return
        }
        onStatus("viewer gone — restoring in \(grace)s")
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.transport == nil, !self.viewerSessionLive else { return }
            self.restoreToNative(status: "display/capture restored to native")
        }
        pendingDisplayRestore = work
        DispatchQueue.main.asyncAfter(deadline: .now() + Double(grace), execute: work)
    }

    /// Main thread. Undo a display switch / capture downscale and rebuild
    /// the capture at the native display size.
    private func restoreToNative(status: String) {
        pendingDisplayRestore?.cancel()
        pendingDisplayRestore = nil
        guard isRunning, captureModified, transport == nil, !viewerSessionLive else { return }
        let hadVirtual = virtualDisplay != nil
        restoreDisplayMode()      // no-op if only the capture was scaled
        geometrySettled = false
        captureModified = false
        lastScaleRequest = nil
        autoScaledDown = false    // native rebuild clears the rung
        autoScaleFull = nil
        encodeQueue.async { [weak self] in self?.autoScaleRecovery = nil }
        onStatus(status)
        // The physical display's mode and bounds settle a moment after a
        // virtual display goes away.
        if hadVirtual {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                guard let self, self.transport == nil, !self.viewerSessionLive else { return }
                self.restartCaptureAtNativeSize()
            }
        } else {
            restartCaptureAtNativeSize()
        }
    }

    /// Main thread. Rebuild the capture at the shared display's current mode.
    private func restartCaptureAtNativeSize() {
        guard isRunning else { return }
        let display = physicalDisplay
        let bounds = CGDisplayBounds(display)
        guard let mode = CGDisplayCopyDisplayMode(display) else { return }
        restartCapture(pixelWidth: mode.pixelWidth,
                       pixelHeight: mode.pixelHeight,
                       pointScale: CGFloat(mode.pixelWidth) / bounds.width,
                       origin: bounds.origin)
    }

    // MARK: - Virtual display (viewer's "Virtual Display" connect option)

    /// Main thread. geoMode 4: share a display made at the viewer's size.
    private func applyVirtualDisplay(widthPoints: Int, heightPoints: Int, scale: Int,
                                     for targetTransport: QUICTransport) {
        guard isLiveSession(targetTransport) else { return }
        if singleWindowID != 0 {
            geometrySettled = true
            reofferGeometryFinal(for: targetTransport)
            return
        }
        guard agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) == nil else {
            applyResize(mode: Int(GeometryMode.native), widthPoints: widthPoints, heightPoints: heightPoints,
                        scale: scale, for: targetTransport)
            return
        }
        let s = max(1, min(2, scale))
        // Points may be odd at 2× (pixels are even either way): rounding a
        // 1470×923 full screen down to 922 would leave a 1 pt gap.
        var w = max(320, min(widthPoints, TileGrid.maxDimension / s))
        var h = max(200, min(heightPoints, TileGrid.maxDimension / s))
        if s == 1 { w &= ~1; h &= ~1 }
        if let vd = virtualDisplay, vd.widthPoints == w, vd.heightPoints == h, vd.scale == s,
           vd.isMirrored, vd.isInMode, captureWidth == w * s, captureHeight == h * s {
            captureModified = true
            onStatus("resize: virtual display already \(w)×\(h) — re-offering final")
            reofferGeometryFinal(for: targetTransport)
            return
        }
        // The viewer's window changed size: resize in place — same display,
        // mirroring kept, no teardown blink.
        if let vd = virtualDisplay, vd.scale == s, vd.resize(widthPoints: w, heightPoints: h) {
            captureModified = true
            appliedDisplaySize = (w, h)
            // Mirroring set up for the old size keeps the physical display
            // at it, and the desktop with it: the Dock would stay laid out
            // for 1470×923 on a 1382×763 display — below its bottom edge.
            // Un-mirror now; sharing re-mirrors once the new mode is in.
            vd.mirror(false)
            onStatus("virtual display → \(w)×\(h)")
            virtualDisplayRequestGen &+= 1
            shareVirtualDisplayWhenReady(vd, attempt: 0, generation: virtualDisplayRequestGen, for: targetTransport)
            return
        }
        // Start from the plain physical display: undo a Client Resolution
        // switch or an older virtual display.
        let hadVirtual = virtualDisplay != nil
        restoreDisplayMode()
        if hadVirtual {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self, weak targetTransport] in
                guard let self, let targetTransport, self.isLiveSession(targetTransport) else { return }
                self.applyVirtualDisplay(widthPoints: widthPoints, heightPoints: heightPoints, scale: scale,
                                         for: targetTransport)
            }
            return
        }
        guard let vd = VirtualDisplay.make(widthPoints: w, heightPoints: h, scale: s) else {
            onStatus("virtual display unavailable — using Client Resolution")
            applyResize(mode: Int(GeometryMode.clientResolution), widthPoints: widthPoints,
                        heightPoints: heightPoints, scale: scale, for: targetTransport)
            return
        }
        if physicalFilter == nil { physicalFilter = lastFilter }
        virtualDisplay = vd
        captureModified = true
        appliedDisplaySize = (w, h)
        appliedDisplayMode = nil
        onStatus("virtual display \(w)×\(h) @\(s)x created (id \(vd.displayID))")
        virtualDisplayRequestGen &+= 1
        shareVirtualDisplayWhenReady(vd, attempt: 0, generation: virtualDisplayRequestGen, for: targetTransport)
    }

    /// Main thread: once the display is online, mirror the physical
    /// displays to it and move the capture onto it.
    private func shareVirtualDisplayWhenReady(_ vd: VirtualDisplay, attempt: Int, generation: UInt64,
                                              for targetTransport: QUICTransport) {
        guard isRunning, singleWindowID == 0, virtualDisplay === vd, virtualDisplayRequestGen == generation else { return }
        // Stale transport: return WITHOUT tearing down `vd`, since a replacement
        // session may have reused the same VirtualDisplay instance.
        guard isLiveSession(targetTransport) else { return }
        // Live session whose permission was revoked mid-setup: fall back to
        // native (which tears down `vd`, waits for the physical display to
        // settle, and re-offers final HELLO so the handshake doesn't wedge).
        guard agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) == nil else {
            applyResize(mode: Int(GeometryMode.native), widthPoints: vd.widthPoints,
                        heightPoints: vd.heightPoints, scale: vd.scale, for: targetTransport)
            return
        }
        let retry = { [weak self, weak targetTransport] in
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) {
                guard let self, let targetTransport else { return }
                self.shareVirtualDisplayWhenReady(vd, attempt: attempt + 1, generation: generation,
                                                  for: targetTransport)
            }
        }
        guard attempt < 30 else { // ~3 s
            onStatus("virtual display never came up — using Client Resolution")
            tearDownVirtualDisplay()
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self, weak targetTransport] in
                guard let self, let targetTransport, self.isLiveSession(targetTransport) else { return }
                self.applyResize(mode: Int(GeometryMode.clientResolution), widthPoints: vd.widthPoints,
                                 heightPoints: vd.heightPoints, scale: vd.scale, for: targetTransport)
            }
            return
        }
        guard vd.isOnline, vd.selectMode() else { retry(); return }
        if !vd.isMirrored { vd.mirror(true) }
        Task { @MainActor [weak self, weak targetTransport] in
            let content = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            guard let self, self.isRunning, self.singleWindowID == 0, self.virtualDisplay === vd,
                  self.virtualDisplayRequestGen == generation else { return }
            guard let targetTransport, self.isLiveSession(targetTransport) else { return }
            guard self.agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) == nil else {
                self.applyResize(mode: Int(GeometryMode.native), widthPoints: vd.widthPoints,
                                 heightPoints: vd.heightPoints, scale: vd.scale, for: targetTransport)
                return
            }
            guard let display = content?.displays.first(where: { $0.displayID == vd.displayID }) else {
                // ScreenCaptureKit lists a new display a beat later.
                try? await Task.sleep(for: .milliseconds(100))
                self.shareVirtualDisplayWhenReady(vd, attempt: attempt + 1, generation: generation,
                                                  for: targetTransport)
                return
            }
            self.lastFilter = SCContentFilter(display: display, excludingWindows: [])
            self.lockStateLock.withLock {
                self.syncedVirtualDisplayID = vd.displayID
                self.syncedCaptureScopeGen &+= 1
            }
            self.invalidateTextFocusForScopeChange()
            let bounds = CGDisplayBounds(vd.displayID)
            self.onStatus("virtual display \(vd.widthPoints)×\(vd.heightPoints) online"
                          + (vd.isMirrored ? ", desktop mirrored to it" : " (mirroring refused)") + " — sharing it")
            self.restartCapture(pixelWidth: vd.widthPoints * vd.scale, pixelHeight: vd.heightPoints * vd.scale,
                                pointScale: CGFloat(vd.scale), origin: bounds.origin, inSession: true)
        }
    }

    /// Main thread. Unmirror, drop the display, point capture back at the
    /// physical display (the caller rebuilds the capture).
    private func tearDownVirtualDisplay() {
        virtualDisplayRequestGen &+= 1
        let hadSynced = lockStateLock.withLock { () -> Bool in
            let had = syncedVirtualDisplayID != 0
            syncedVirtualDisplayID = 0
            if had { syncedCaptureScopeGen &+= 1 }
            return had
        }
        if hadSynced { invalidateTextFocusForScopeChange() }
        guard let vd = virtualDisplay else { return }
        vd.mirror(false)
        virtualDisplay = nil // releasing it removes the display
        if singleWindowID == 0, let physicalFilter { lastFilter = physicalFilter }
        physicalFilter = nil
        appliedDisplaySize = nil
        onStatus("virtual display removed")
    }

    private func restoreDisplayMode() {
        tearDownVirtualDisplay()
        appliedDisplaySize = nil
        appliedDisplayMode = nil
        if let original = originalDisplayMode {
            setDisplayMode(original, on: physicalDisplay)
            originalDisplayMode = nil
        }
    }

    /// Reliable display-mode switch via a configuration transaction. Bare
    /// CGDisplaySetDisplayMode silently no-ops in some contexts (a
    /// down-switch can take while the delayed restore does not); the
    /// begin/configure/complete transaction applies deterministically.
    @discardableResult
    private func setDisplayMode(_ mode: CGDisplayMode, on display: CGDirectDisplayID) -> Bool {
        var config: CGDisplayConfigRef?
        guard CGBeginDisplayConfiguration(&config) == .success, let config else { return false }
        CGConfigureDisplayWithDisplayMode(config, display, mode, nil)
        // .forAppOnly: the system reverts the mode when this process exits —
        // including a crash or force-quit. `.permanently` would leave the
        // user's monitor at the viewer's resolution across logout and
        // reboot whenever the graceful restore path didn't run.
        return CGCompleteDisplayConfiguration(config, .forAppOnly) == .success
    }

    /// Follow the viewer's pause/resume hint (called on encodeQueue via the
    /// engine hook): 1 fps while paused, 60 otherwise.
    private func applyCaptureRate(paused: Bool, transport: QUICTransport?) {
        DispatchQueue.main.async { [weak self, weak transport] in
            guard let self, self.isLiveSession(transport) else { return }
            self.capture.setFrameRate(paused ? 1 : 60)
        }
    }

    /// Clean-benchmark recording: arm after `delay` (menu closed, screen
    /// settled), auto-stop after `duration` — the recorder never captures
    /// its own UI being operated (the stop menu's vibrancy blur can be 71 %
    /// of a typing trace's changes).
    func timedRecording(delaySeconds: Double = 5, durationSeconds: Double = 30) {
        onStatus("timed recording: starts in \(Int(delaySeconds)) s, runs \(Int(durationSeconds)) s — hands off the menu bar")
        encodeQueue.asyncAfter(deadline: .now() + delaySeconds) { [weak self] in
            guard let self else { return }
            self.recordingArmed = true
            DispatchQueue.main.async {
                self.isRecording = true
                if self.isListening && !self.isRunning { self.beginCapture() }
            }
            self.onStatus("⏺ timed recording started")
            self.encodeQueue.asyncAfter(deadline: .now() + durationSeconds) { [weak self] in
                guard let self, self.recordingArmed || self.recorder != nil else { return }
                self.recordingArmed = false
                DispatchQueue.main.async {
                    self.isRecording = false
                    self.stopCaptureIfIdle()
                }
                self.closeRecorder(status: self.recorder != nil
                    ? "⏹ timed recording done — trace saved: \(self.recordName)"
                    : "⏹ timed recording done (no frames)")
            }
        }
    }

    func toggleRecording() {
        let arming = !isRecording
        isRecording = arming
        if arming && isListening && !isRunning { beginCapture() } // a trace needs frames, viewer or not
        encodeQueue.async { [self] in
            recordingArmed = arming
            if arming {
                onStatus("recording armed — waiting for frames (move the cursor)")
            } else {
                closeRecorder(status: recorder != nil ? "trace saved: \(recordName)" : "recording cancelled")
            }
        }
        if !arming && transport == nil { stopCaptureIfIdle() }
    }

    /// encodeQueue only. `status` once the capture is compressed into its trace.
    private func closeRecorder(status: String) {
        guard let recorder, let raw = recordRaw else {
            onStatus(status)
            return
        }
        onStatus("compressing \(recordName) (\(recorder.frameCount) frames)")
        self.recorder = nil
        recordRaw = nil
        compressTrace(raw, status: status)
    }

    /// A raw capture into its trace, on `traceQueue`.
    private func compressTrace(_ raw: URL, status: String) {
        let encodeQueue = encodeQueue
        traceQueue.async { [self] in
            let trace = raw.deletingPathExtension().appendingPathExtension("scap")
            let result = Result { try ScapRaw.finish(raw: raw, to: trace) }
            encodeQueue.async { [self] in
                switch result {
                case .success: onStatus(status)
                case let .failure(error): onStatus("trace compression failed, raw capture kept (\(raw.lastPathComponent)): \(error)")
                }
            }
        }
    }

    /// Finishes the captures an earlier run was stopped in the middle of (a quit while compressing,
    /// a crash): they're in the traces folder as raw files.
    func recoverInterruptedTraces() {
        for raw in ScapRaw.leftovers(in: AppPaths.dataDirectory.appendingPathComponent("traces")) {
            onStatus("compressing \(raw.lastPathComponent), left from an earlier run")
            compressTrace(raw, status: "trace saved: \(raw.deletingPathExtension().lastPathComponent).scap")
        }
    }

    // MARK: - Frames (capture's latest slot → encodeQueue)

    private func drain() {
        guard let taken = slot.take() else { return }
        guard acceptsFrames else { return } // a stopped stream's last frames
        let sampleBuffer = taken.buffer
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer) // padded — stride-aware everywhere
        let frame = UnsafeRawBufferPointer(start: base, count: bytesPerRow * height)
        var rects = dirtyRects(from: sampleBuffer, width: width, height: height)
        if taken.overflowed {
            rects = nil
        } else if rects != nil {
            for attachments in taken.superseded {
                guard let more = dirtyRects(attachments: attachments, width: width, height: height) else {
                    rects = nil
                    break
                }
                rects! += more
            }
        }
        supersededFrames += taken.superseded.count
        let nowUS = MonotonicClock.nowUS
        // capture_ts (§3.3): SCK's presentation timestamp rides the host-time
        // clock — the same monotonic domain as MonotonicClock — so loopback
        // glass-to-glass includes SCK-internal and latest-slot latency.
        let pts = sampleBuffer.presentationTimeStamp
        let captureUS = pts.isValid && pts.seconds > 0 ? UInt64(pts.seconds * 1_000_000) : nowUS

        // Heartbeat: makes "is capture alive?" and rect-hint health visible.
        frameCount += 1
        if rects != nil { framesWithRects += 1 }
        if frameCount == 1 || frameCount % 120 == 0 {
            let recording = recorder != nil ? ", recording \(recordName) (\(recorder!.frameCount) frames)" : ""
            onStatus("capturing \(width)×\(height) — \(frameCount) frames, rects on \(framesWithRects), "
                     + "superseded \(supersededFrames)\(recording)")
        }

        frameWidth = width
        frameHeight = height
        if let waiting = engineAwaitsFrame, engine == nil {
            // The session's first frame (capture started as its viewer connected): the
            // engine at the size capture delivers, its HELLO now if the transport is up.
            engineAwaitsFrame = nil
            let made = makeEngine(on: waiting, width: width, height: height, startFrameSeq: 1)
            engine = made
            if engineStartPending {
                engineStartPending = false
                made.unlockAvailable = canRemoteUnlock(peer: waiting.peerCertificate)
                made.start(nowUS: MonotonicClock.nowUS)
            }
        }
        record(frame: frame, bytesPerRow: bytesPerRow, width: width, height: height,
               rects: rects ?? [], nowUS: captureUS)
        guard let engine, engine.grid.width == width, engine.grid.height == height else { return }
        changeHotspots.note(rects, verdict: lastRectsVerdict) // only while a session reports (bounded tally)
        engine.encodeTick(frame: frame, bytesPerRow: bytesPerRow, dirtyRects: rects,
                          captureTimestampUS: captureUS, nowUS: nowUS)
        reportTelemetry(engine, nowUS: nowUS)
        lastFrame = sampleBuffer
        lastCaptureUS = nowUS
    }

    /// encodeQueue only (10 ms cadence). Position rides the control tunnel —
    /// measured to stay snappy even with the datagram path saturated — so
    /// the composited pointer moves at control latency, ahead of frames.
    private func publishCursorState(_ engine: HostEngine) {
        guard engine.cursorNegotiated else { return }
        if !cursorMetadataActive {
            cursorMetadataActive = true
            DispatchQueue.main.async { [weak self] in self?.enableCursorMetadata() }
        }
        guard let loc = CGEvent(source: nil)?.location else { return }
        let scale = mappingScale
        let x = Int((loc.x - contentOrigin.x) * scale)
        let y = Int((loc.y - contentOrigin.y) * scale)
        let visible = x >= 0 && y >= 0
            && x < frameWidth && y < frameHeight
        if x != lastCursorX || y != lastCursorY || visible != lastCursorVisible {
            lastCursorX = x
            lastCursorY = y
            lastCursorVisible = visible
            engine.publishCursor(x: max(0, x), y: max(0, y), visible: visible)
        }
    }

    /// Main thread: stop burning the pointer into pixels and start following
    /// the system cursor image (4 Hz + dedupe — shape changes are rare).
    private func enableCursorMetadata() {
        // NSCursor.currentSystem is on its way out ("will always be nil in a
        // future version of macOS", SDK 27) with no replacement for reading
        // the system cursor's image. Without it, keep the cursor burned into
        // the pixels rather than stream positions with no shape.
        guard NSCursor.currentSystem != nil else {
            onStatus("system cursor image unavailable — cursor stays in the pixels")
            return
        }
        capture.setShowsCursor(false)
        onStatus("cursor-as-metadata active (showsCursor off)")
        // Fresh session: forget the last-sent shape so the initial publish
        // below actually ships (the hash dedupe is per-connection state).
        lastCursorImageHash = 0
        lastCursorImageSend = .distantPast
        // 30 Hz poll, send-on-change: frequency costs only a tiny hash check —
        // bytes ship solely when the shape changes, so shape latency drops to
        // ≤33 ms with ~zero steady-state bandwidth. The min-send interval is
        // the safety valve against a pathologically flapping shape.
        cursorImageTimer?.invalidate()
        cursorImageTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
            self?.publishCursorImageIfChanged()
        }
        publishCursorImageIfChanged()
    }

    /// Main thread. NSCursor.currentSystem tracks the system-wide pointer.
    private func publishCursorImageIfChanged() {
        // No fallback to NSCursor.current: that is THIS app's cursor, not
        // the one on screen.
        guard let cursor = NSCursor.currentSystem else { return }
        let image = cursor.image
        guard image.size.width > 0, image.size.height > 0 else { return }
        // Pick the sharpest wire-valid bitmap up to 2× (system cursors also carry
        // 5×/10× Accessibility-zoom reps that exceed CURSOR_IMAGE's scale ≤ 4 bound).
        let bitmapReps = image.representations.compactMap { $0 as? NSBitmapImageRep }
        let rep: NSBitmapImageRep
        let w: Int
        let h: Int
        let scale: Int
        if let choice = CursorImageSelection.pick(
            pointWidth: image.size.width,
            representations: bitmapReps.map { ($0.pixelsWide, $0.pixelsHigh) }
        ) {
            rep = bitmapReps[choice.index]
            w = choice.width
            h = choice.height
            scale = choice.scale
        } else if let fallback = bitmapReps.max(by: { $0.pixelsWide < $1.pixelsWide }) ?? tiffRep(of: image),
                  let target = CursorImageSelection.fallbackTargetSize(pointSize: image.size) {
            rep = fallback
            w = target.width
            h = target.height
            scale = target.scale
        } else {
            return
        }
        var bgra = [UInt8](repeating: 0, count: w * h * 4)
        let ok = bgra.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h,
                                      bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                                        | CGBitmapInfo.byteOrder32Little.rawValue),
                  let cg = rep.cgImage else { return false }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return }
        var hasher = Hasher()
        hasher.combine(w)
        hasher.combine(h)
        hasher.combine(scale)
        hasher.combine(bgra)
        let hash = hasher.finalize()
        guard hash != lastCursorImageHash,
              Date().timeIntervalSince(lastCursorImageSend) > 0.05 else { return }
        lastCursorImageHash = hash
        lastCursorImageSend = Date()
        let hx = Int((cursor.hotSpot.x * CGFloat(w) / image.size.width).rounded())
        let hy = Int((cursor.hotSpot.y * CGFloat(h) / image.size.height).rounded())
        encodeQueue.async { [weak self, bgra] in
            self?.engine?.publishCursorImage(width: w, height: h, hotspotX: hx, hotspotY: hy,
                                             scale: scale, bgra: bgra)
        }
    }

    private func tiffRep(of image: NSImage) -> NSBitmapImageRep? {
        guard let tiff = image.tiffRepresentation else { return nil }
        return NSBitmapImageRep(data: tiff)
    }

    /// encodeQueue only. Synthetic encode tick from the retained frame while
    /// captures are quiet but the engine still has deliverable work. Passes
    /// `dirtyRects: []` (not `nil`): `lastFrame` is unchanged since the last
    /// capture, so only owed/missed tiles (repaint, carry, cold start) need
    /// service — avoiding a 30 Hz full-frame hash + video copy/diff that
    /// pins `encodeDuty` above `SendGovernor.dutyGrowthCeiling`.
    private func drainPendingWhileStatic(nowUS: UInt64) {
        guard let engine, engine.state == .running,
              nowUS &- lastCaptureUS > 100_000,          // captures have gone quiet
              nowUS &- lastSyntheticTickUS > 33_000,     // ~30 Hz drain cadence
              engine.hasPendingWork,
              let sampleBuffer = lastFrame,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer),
              CVPixelBufferGetWidth(pixelBuffer) == engine.grid.width,
              CVPixelBufferGetHeight(pixelBuffer) == engine.grid.height else { return }
        lastSyntheticTickUS = nowUS
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let frame = UnsafeRawBufferPointer(start: base, count: bytesPerRow * height)
        engine.encodeTick(frame: frame, bytesPerRow: bytesPerRow, dirtyRects: [],
                          captureTimestampUS: nowUS, nowUS: nowUS)
        reportTelemetry(engine, nowUS: nowUS)
    }

    /// encodeQueue only. Instant lines on lifecycle transitions; rolling
    /// rates every ~2 s alongside the capture heartbeat.
    private func reportTelemetry(_ engine: HostEngine, nowUS: UInt64) {
        let s = engine.stats
        // New session's engine: its counters restart at 0. Identity alone
        // misses it when the new engine reuses the old one's address (a
        // `bw -143711 Kbps` line); counters going backwards can't lie.
        let p0 = telePrevStats
        if telePrevEngine != ObjectIdentifier(engine) || s.bytesOut < p0.bytesOut
            || s.tilesSent < p0.tilesSent || s.videoFramesSent < p0.videoFramesSent {
            telePrevEngine = ObjectIdentifier(engine)
            telePrevStats = HostStats()
            telePrevUS = nowUS
        }
        let p = telePrevStats
        if s.videoRegionsFormed != p.videoRegionsFormed {
            onStatus("▶ video region FORMED — codec \(VideoCodec.name(engine.activeVideoCodec))")
        }
        if s.videoRegionsDissolved != p.videoRegionsDissolved {
            onStatus("■ video region DISSOLVED — lossless repaint queued")
        }
        if s.videoRefreshes != p.videoRefreshes {
            // Soft text that never sharpens while this never shows = the
            // re-sharpen isn't triggering; soft right after it = the
            // keyframe itself is starved (vcap).
            let cap = engine.videoRate.bitrateCap.map { String(format: "%.2f Mbps", Double($0) / 1e6) } ?? "none"
            onStatus("◆ video RE-SHARPENED — keyframe after the screen settled (vcap \(cap))")
        }
        if telePrevUS == 0 { telePrevUS = nowUS }
        let dtUS = nowUS &- telePrevUS
        if dtUS >= 2_000_000 {
            let dt = Double(dtUS) / 1_000_000
            // Bitrate (not byterate): Kbps/Mbps, decimal kilo like every
            // network tool.
            let kbps = Double(s.bytesOut - p.bytesOut) * 8 / dt / 1000
            let videoKbps = Double(s.videoBytesSent - p.videoBytesSent) * 8 / dt / 1000
            let tiles = s.tilesSent - p.tilesSent
            let refs = s.cacheRefsSent - p.cacheRefsSent
            let scrolls = s.scrollsSent - p.scrollsSent
            let dropped = s.batchesDropped - p.batchesDropped
            var line = kbps >= 1000
                ? String(format: "bw %.1f Mbps", kbps / 1000)
                : String(format: "bw %.0f Kbps", kbps)
            if engine.activeVideoRegionCount > 0 {
                let fps = Double(s.videoFramesSent - p.videoFramesSent) / dt
                let video = videoKbps >= 1000
                    ? String(format: "%.1f Mbps", videoKbps / 1000)
                    : String(format: "%.0f Kbps", videoKbps)
                line += String(format: " (video %@, %.0f fps, %@)",
                               video, fps, VideoCodec.name(engine.activeVideoCodec))
            }
            line += " · tiles \(tiles)"
            if refs > 0 { line += " · cache-refs \(refs)" }
            if scrolls > 0 { line += " · scrolls \(scrolls)" }
            if dropped > 0 { line += " · capture-drops \(dropped)" }
            let qdown = s.qualityDowngrades - p.qualityDowngrades
            let qup = s.qualityUpgrades - p.qualityUpgrades
            if qdown > 0 { line += " · quality↓\(qdown)" }
            if qup > 0 { line += " · quality↑\(qup)" }
            let sharpOn = s.sharpCeilingOn - p.sharpCeilingOn
            let sharpOff = s.sharpCeilingOff - p.sharpCeilingOff
            if sharpOn > 0 { line += " · sharp on" }
            let inputs = s.inputUpdateCount - p.inputUpdateCount
            if inputs > 0 {
                let avgMS = Double(s.inputUpdateUSSum &- p.inputUpdateUSSum) / Double(inputs) / 1000
                line += String(format: " · input→update %.0f ms (%d)", avgMS, inputs)
            }
            if sharpOff > 0 { line += " · sharp off (pressure)" }
            if s.smoothFloorOn > p.smoothFloorOn { line += " · smooth on (thin link)" }
            if s.smoothFloorOff > p.smoothFloorOff { line += " · smooth off (link has room)" }
            // Still region tiles handed back to exact pixels while video runs
            // (free reveals, lossless records) — soft text with neither
            // showing means the handoff isn't firing.
            let reveals = s.overlayHandoffReveals - p.overlayHandoffReveals
            let records = s.overlayHandoffRecords - p.overlayHandoffRecords
            if reveals > 0 || records > 0 { line += " · handoff reveal \(reveals) record \(records)" }
            let nacks = s.deltaNacksRepaired - p.deltaNacksRepaired
            let digests = s.scrollDigestRepairs - p.scrollDigestRepairs
            let deferred = s.governorDeferredTiles - p.governorDeferredTiles
            if nacks > 0 { line += " · nack-repairs \(nacks)" }
            if digests > 0 { line += " · digest-repairs \(digests)" }
            if deferred > 0 { line += " · gov-deferred \(deferred)" }
            line += String(format: " · srtt %.1f ms · path %.0f ms · pace %.0f MB/s · rate %.1f MB/s · encode %d%%",
                           Double(engine.srttUS) / 1000, Double(engine.ackDelayUS) / 1000,
                           Double(s.datagramPaceRate) / 1e6, Double(s.governorRate) / 1e6, s.encodeDutyPercent)
            // The link as the viewer reports it (RECEIVED, §4.9): the most
            // it delivered in ~10 s (a lower bound: a quiet screen sends
            // little), and its capacity, what arrived while the path was
            // queued in ~10 s / ~60 s ("—" until a span queues).
            let reading = engine.linkReading(nowUS: nowUS)
            if reading.reports > 0 {
                func mbps(_ v: Int) -> String { v == 0 ? "—" : String(format: "%.2f", Double(v) * 8 / 1e6) }
                line += " · link rx \(mbps(reading.delivered)) cap \(mbps(reading.recentCapacity))/\(mbps(reading.capacity)) Mbps"
            }
            if engine.activeVideoRegionCount > 0 {
                // Video send control (VideoRateController): link estimate,
                // encoder cap, network queue, frames skipped by the gate.
                let skips = s.videoBacklogSkips - p.videoBacklogSkips
                let paces = s.videoPacingSkips - p.videoPacingSkips
                // vlink/vcap stay unmeasured until the video stream first
                // backs up — a link that keeps up is never capped.
                let link = engine.videoRate.rate == 0 ? "unmeasured"
                    : String(format: "%.2f Mbps", Double(engine.videoRate.rate * 8) / 1e6)
                let cap = engine.videoRate.bitrateCap.map { String(format: "%.2f Mbps", Double($0) / 1e6) } ?? "none"
                line += " · vlink \(link) · vcap \(cap)"
                line += String(format: " · netq %.0f ms · vskips %d",
                               Double(engine.videoNetworkQueueUS ?? 0) / 1000, skips)
                if paces > 0 { line += " · vpace \(paces)" }
                // The encoder's side: frames skipped because it was still
                // busy, and its mean submit → delivery time.
                let encoded = s.videoEncodeCount - p.videoEncodeCount
                let encodeMS = encoded > 0
                    ? Double(s.videoEncodeUSSum &- p.videoEncodeUSSum) / Double(encoded) / 1000 : 0
                line += String(format: " · vfull %d · venc %.1f ms",
                               s.videoEncoderFullSkips - p.videoEncoderFullSkips, encodeMS)
                let effortTier = engine.activeVideoEffortTier
                if effortTier > 0 { line += " · veffort \(effortTier)" }
            }
            line += " · " + changeHotspots.summaryAndReset()
            onStatus(line)
            telePrevStats = s
            telePrevUS = nowUS
        } else {
            // Transition detection must not wait for the heartbeat window.
            telePrevStats.videoRegionsFormed = s.videoRegionsFormed
            telePrevStats.videoRegionsDissolved = s.videoRegionsDissolved
            telePrevStats.videoRefreshes = s.videoRefreshes
        }
    }

    /// Dirty rects are hints only (§4.3); on any parse doubt return nil (full
    /// scan — the hash gate keeps it correct either way).
    private func dirtyRects(from sampleBuffer: CMSampleBuffer, width: Int, height: Int) -> [DirtyRect]? {
        guard let attachments = FrameInfo.attachments(of: sampleBuffer) else {
            lastRectsVerdict = .noAttachments
            return nil
        }
        return dirtyRects(attachments: attachments, width: width, height: height)
    }

    private func dirtyRects(attachments: [SCStreamFrameInfo: Any], width: Int, height: Int) -> [DirtyRect]? {
        if frameCount < 3 {
            // One-shot shape dump: what does the attachment actually look like?
            let value = attachments[.dirtyRects]
            print("glassact-host: dirtyRects attachment type=\(value.map { String(describing: type(of: $0)) } ?? "ABSENT") "
                + "value=\(String(describing: value).prefix(400))")
        }
        let read = FrameInfo.dirtyRects(attachments, frameWidth: width, frameHeight: height)
        lastRectsVerdict = read.verdict
        return read.rects
    }

    private var lastRectsVerdict = FrameInfo.DirtyRectVerdict.ok

    // MARK: - Transport wiring

    /// Main thread. Creates the listener if listening and none exists; a
    /// listener failure (port in use, interface loss) retries every 2 s.
    private func ensureServer() {
        guard isListening, server == nil, let identity else { return }
        do {
            let gate = signInGate
            let srv = try QUICServer(port: Self.controlPort, identity: identity,
                                     authorizePeer: { [weak self] peer in
                                         self?.authorize(peer: peer) ?? false
                                     },
                                     signIn: { request, peer, address, reply in
                                         gate.handle(request, peer: peer, address: address, reply: reply)
                                     })
            srv.onTransport = { [weak self] transport in
                DispatchQueue.main.async { self?.adopt(transport) }
            }
            srv.onReady = { [weak self] in
                self?.onStatus("listening on \(Self.controlPort) — capturing only while a viewer is connected")
                DispatchQueue.main.async {
                    guard let self, self.isListening, !self.viewerSessionLive else { return }
                    self.phase = .listening
                }
            }
            srv.onFailed = { [weak self, weak srv] reason in
                DispatchQueue.main.async {
                    guard let self, let srv, self.server === srv else { return }
                    self.server = nil
                    self.onStatus("\(reason) — retrying in 2 s")
                    self.retryServer()
                }
            }
            srv.start()
            server = srv
        } catch {
            onStatus("listen failed: \(error) — retrying in 2 s")
            retryServer()
        }
    }

    private func retryServer() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self, self.isListening, self.server == nil else { return }
            self.ensureServer()
        }
    }

    // MARK: - Lock screen on disconnect

    static let lockOnDisconnectKey = "glassact.lockOnDisconnect"
    /// A viewer that isn't back within this long is gone, not a Wi-Fi blip
    /// (the viewer's reconnect policy retries within seconds).
    static let lockGraceSeconds = 30

    /// Main thread. Persisted; default on — a remote session must not leave
    /// the Mac unlocked and unattended when the viewer drops.
    var lockOnDisconnect: Bool {
        get { UserDefaults.standard.object(forKey: Self.lockOnDisconnectKey) as? Bool ?? true }
        set {
            UserDefaults.standard.set(newValue, forKey: Self.lockOnDisconnectKey)
            if !newValue {
                pendingLock?.cancel(); pendingLock = nil
            }
            onStatus(newValue ? "lock on disconnect: on" : "lock on disconnect: off")
        }
    }

    /// Main thread: lock unless a viewer is back or sharing was stopped
    /// locally (someone is at the Mac). A viewer that left on purpose
    /// (`clean`) gets it a second later, once the display restore has
    /// settled (macOS refuses mode changes at the lock screen); a dropped
    /// connection gets `lockGraceSeconds` to come back.
    private func scheduleLockAfterDisconnect(clean: Bool) {
        guard lockOnDisconnect else { return }
        guard lockedWhenViewerArrived else {
            onStatus("viewer gone — leaving the screen unlocked, as it was when the viewer connected")
            return
        }
        pendingLock?.cancel()
        let delay = clean ? 1 : Self.lockGraceSeconds
        onStatus(clean ? "viewer left — locking the screen"
                       : "viewer gone — locking the screen in \(delay)s unless it reconnects")
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.isListening, self.lockOnDisconnect, !self.viewerSessionLive else { return }
            self.pendingLock = nil
            MainActor.assumeIsolated { self.lockScreen { locked in
                if locked {
                    self.onStatus("screen locked (viewer disconnected)")
                } else {
                    self.onStatus("couldn't lock the screen — neither login.framework's lock nor ⌃⌘Q locked it "
                                  + "within 3 s (does Glass Act Host have Device Control?)")
                }
            } }
        }
        pendingLock = work
        DispatchQueue.main.asyncAfter(deadline: .now() + Double(delay), execute: work)
    }

    /// Main thread. Locks the session with login.framework's private
    /// `SACLockScreenImmediate`, what the Apple menu's Lock Screen calls (present
    /// since 10.13): no shortcut setting, remapper or keyboard layout changes it.
    /// ⌃⌘Q, the shortcut, posted as keystrokes, is the fallback: where the call is
    /// missing, or hasn't locked within a second. A shortcut alone was fragile: it
    /// can be remapped in App Shortcuts, a remapper can take it, the key posted is
    /// Q's position (A on AZERTY), and on a macOS 14.8 Host it didn't lock (#166).
    /// `done` gets whether the screen actually locked, from the system's
    /// `screenIsLocked` notification or the session's state within 3 s.
    @MainActor private func lockScreen(then done: @escaping @MainActor (Bool) -> Void) {
        if Self.screenIsLocked { done(true); return }
        let center = DistributedNotificationCenter.default()
        let state = LockAttempt()
        state.observer = center.addObserver(forName: NSNotification.Name("com.apple.screenIsLocked"),
                                            object: nil, queue: .main) { _ in
            MainActor.assumeIsolated { state.finish(true, done) }
        }
        let postShortcut = {
            let q: CGKeyCode = 12
            if let down = CGEvent(keyboardEventSource: nil, virtualKey: q, keyDown: true),
               let up = CGEvent(keyboardEventSource: nil, virtualKey: q, keyDown: false) {
                down.flags = [.maskControl, .maskCommand]
                up.flags = [.maskControl, .maskCommand]
                down.post(tap: .cghidEventTap)
                up.post(tap: .cghidEventTap)
            }
        }
        if let lockNow = Self.lockScreenImmediate {
            _ = lockNow()
        } else {
            onStatus("login.framework's lock isn't there — posting ⌃⌘Q")
            postShortcut()
        }
        // (the notification can come before the session's state says locked, or
        // not at all: also look at the state every quarter second)
        for tick in 1...12 {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25 * Double(tick)) { [weak self] in
                MainActor.assumeIsolated {
                    if Self.screenIsLocked {
                        state.finish(true, done)
                    } else if tick == 4, Self.lockScreenImmediate != nil, !state.answered {
                        self?.onStatus("login.framework's lock didn't lock within 1 s — posting ⌃⌘Q")
                        postShortcut()
                    } else if tick == 12 {
                        state.finish(false, done)
                    }
                }
            }
        }
    }

    /// login.framework's `SACLockScreenImmediate`, looked up at run time (private
    /// API: nil if a macOS release drops it).
    private static let lockScreenImmediate: (@convention(c) () -> Int32)? = {
        guard let handle = dlopen("/System/Library/PrivateFrameworks/login.framework/Versions/Current/login", RTLD_LAZY),
              let symbol = dlsym(handle, "SACLockScreenImmediate") else { return nil }
        return unsafeBitCast(symbol, to: (@convention(c) () -> Int32).self)
    }()

    /// One lock attempt: answers once, then stops listening (main thread).
    @MainActor private final class LockAttempt {
        var observer: (any NSObjectProtocol)?
        private(set) var answered = false
        func finish(_ locked: Bool, _ done: @MainActor (Bool) -> Void) {
            guard !answered else { return }
            answered = true
            if let observer { DistributedNotificationCenter.default().removeObserver(observer) }
            done(locked)
        }
    }

    /// Live lock-screen reading from `CGSessionCopyCurrentDictionary`, or `nil`
    /// when WindowServer's session dictionary is temporarily unavailable.
    static var screenLockReading: Bool? {
        guard let info = CGSessionCopyCurrentDictionary() as? [String: Any] else { return nil }
        return (info["CGSSessionScreenIsLocked"] as? Bool) ?? false
    }

    /// The session's screen is locked (`CGSessionCopyCurrentDictionary`).
    static var screenIsLocked: Bool {
        screenLockReading == true
    }

    /// True only when `CGSessionCopyCurrentDictionary` explicitly confirms this
    /// login session owns the console (fail-closed if unavailable).
    static var sessionIsOnConsole: Bool {
        guard let info = CGSessionCopyCurrentDictionary() as? [String: Any] else { return false }
        return (info[kCGSessionOnConsoleKey as String] as? Bool) ?? false
    }

    // MARK: - Bandwidth setting

    static let bandwidthDefaultsKey = "glassact.bandwidthLimitMbit"
    /// 0 = Auto (follow the link). Choices offered in the menu.
    static let bandwidthChoicesMbit = [0, 25, 50, 100]

    /// Main thread. Persisted; the default (nothing stored) is Auto.
    var bandwidthLimitMbit: Int {
        get { UserDefaults.standard.integer(forKey: Self.bandwidthDefaultsKey) }
        set {
            UserDefaults.standard.set(newValue, forKey: Self.bandwidthDefaultsKey)
            let limit = Self.rateLimit(forMbit: newValue)
            encodeQueue.async { [weak self] in self?.engine?.rateLimit = limit } // live session too
            onStatus(newValue == 0 ? "bandwidth: auto (follows the link)" : "bandwidth: limited to \(newValue) Mbit/s")
        }
    }

    static func rateLimit(forMbit mbit: Int) -> RateLimit {
        mbit > 0 ? .megabits(mbit) : .auto
    }

    /// Build + wire a HostEngine (all engine.onX callbacks + caps). Shared by
    /// the initial session and in-session geometry rebuilds (§4.10). Transport
    /// handlers route through `self.engine`, so swapping `self.engine` to the
    /// engine returned here is all a rebuild needs.
    private func makeEngine(on transport: QUICTransport, width: Int, height: Int,
                            startFrameSeq: UInt32) -> HostEngine {
        let encodeQueue = self.encodeQueue
        // Video (§4.6): pinned full-screen hardware HEVC, or AV1 when the
        // Viewer opted in (it advertises AV1 only then). AV1 comes first, so a
        // Viewer that asks for it gets it; where `av1Encoder` can't run, only
        // HEVC is offered.
        let video = Self.videoEnabled
        let encoders = HostVideoEncoders(choice: Self.av1Encoder, callbackQueue: encodeQueue)
        let engine = HostEngine(
            width: width, height: height, transport: transport,
            videoEncoderFactory: video ? { encoders.encoder(forCodec: $0) } : nil,
            videoCodecPreference: encoders.preference,
            videoAV1FromGlassAct: encoders.av1FromGlassAct,
            startFrameSeq: startFrameSeq,
            clock: { MonotonicClock.nowUS })
        let locked = isScreenLockedNow
        let notice = effectiveHostNotice(locked: locked)
        if notice != HostNotice.none { engine.setHostNotice(notice) }
        if locked, !lockStateLock.withLock({ screenLock.isLocked }) {
            DispatchQueue.main.async { [weak self] in self?.refreshScreenLockState() }
        }
        if let d = sharedDisplayPixelSize() { engine.setHostDisplaySize(width: d.width, height: d.height) }
        // Advertise single-window support unless the screen is locked (while
        // locked, omitting the cap makes older Viewers fall straight back to
        // the full-display Lock Screen instead of an empty picker).
        // A settled geometry is only final while the display is still in the
        // mode it settled on: if the display left it (macOS can revert it
        // between reconnects), let the viewer's request through.
        if geometrySettled, let applied = appliedDisplaySize {
            let now = CGDisplayBounds(physicalDisplay).size
            if Int(now.width) != applied.width || Int(now.height) != applied.height {
                onStatus("display is \(Int(now.width))×\(Int(now.height)), not the \(applied.width)×\(applied.height) "
                         + "set for the viewer — renegotiating geometry")
                geometrySettled = false
            }
        }
        engine.extraHelloCaps = (geometrySettled ? WireCaps.geometryFinal : 0)
            | (locked ? 0 : WireCaps.windowList)
            | WireCaps.logUpload
            | WireCaps.agentControl | WireCaps.displayList
            | (VirtualDisplay.isAvailable ? WireCaps.virtualDisplay : 0)
        engine.rateLimit = Self.rateLimit(forMbit: bandwidthLimitMbit)
        if !video {
            onStatus("GLASSACT_TILE_ONLY: video off — lossless tiles only")
        } else {
            onStatus("video encoders: \(encoders.summary)")
        }
        // First-picture timing, host half (the viewer logs `first_picture`):
        // the first video frame's size and encode time, and how long after
        // the connection it left.
        engine.onFirstVideoFrame = { [weak self] bytes, sync, encodeUS in
            guard let self else { return }
            let sinceConnect = self.viewerConnectedUS == 0 ? "-"
                : String((MonotonicClock.nowUS &- self.viewerConnectedUS) / 1000)
            self.onStatus("first video frame: \(bytes / 1024) KB \(sync ? "keyframe" : "delta"), encode "
                          + "\(encodeUS / 1000) ms, handed \(sinceConnect) ms after connect")
        }
        engine.onVideoCodecChanged = { [weak self] codec in
            self?.onStatus(codec.map { "video codec: \(VideoCodec.name($0))" }
                           ?? "video off — lossless tiles")
        }
        // Cursor state is SESSION-scoped, but lives on the controller: without
        // this reset, only the first session after app launch would receive
        // the cursor image (the metadata latch stays set and the image
        // resends only on a shape-hash change): hover works, but no cursor
        // shows after a reconnect.
        cursorMetadataActive = false
        lastCursorX = Int.min
        lastCursorY = Int.min
        lastCursorVisible = false
        let tid = ObjectIdentifier(transport)
        engine.onInput = { [weak self] kind, cx, cy, a, b in
            self?.injectInput(kind: kind, canvasX: cx, canvasY: cy, a: a, b: b, transportID: tid)
        }
        engine.onClipboard = { [weak self, weak transport] format, data in
            guard let self else { return }
            let agent = self.agentAccess.isAgentDriving(for: tid)
            if let denial = self.agentAccess.admit(transportID: tid, agentInput: agent) {
                self.agentAudit.denied("clipboard", denial.reason)
                return
            }
            if agent { self.agentAudit.log("\(self.agentTag) set the clipboard (\(data.count) bytes)") }
            DispatchQueue.main.async { [weak self, weak transport] in
                guard let self, let transport, self.isLiveSession(transport),
                      self.agentAccess.admitShare(transportID: tid) == nil else { return }
                self.applyInboundClipboard(format, data)
            }
        }
        engine.onTextInput = { [weak self] text in
            guard let self else { return }
            if let denial = self.agentAccess.admit(transportID: tid, agentInput: true) {
                self.agentAudit.denied("typing", denial.reason)
                return
            }
            if self.isScreenLockedNow || self.isSessionOffScreenNow {
                self.agentAudit.denied("typing", "agents cannot type while the screen is locked or off console")
                return
            }
            self.agentAudit.log("\(self.agentTag) typed \(text.count) characters")
            self.injectText(text)
        }
        engine.onAgentState = { [weak self, weak engine, weak transport] active, rawLabel in
            guard let self else { return }
            // The label goes into status and audit lines: no line breaks or
            // direction overrides to forge one with.
            let label = String(String.UnicodeScalarView(rawLabel.unicodeScalars.filter {
                !CharacterSet.controlCharacters.contains($0)
            }))
            let state = self.agentAccess.agentState(transportID: tid, active: active, label: label)
            guard state.accepted else { return }
            // A headless agent's name goes on its approval (a person's viewer
            // keeps its own identity even while an agent borrows it).
            if let peer = transport?.peerCertificate, self.authorizedViewers.isAgentPeer(peer) {
                self.authorizedViewers.noteLabel(peer.fingerprint, label: label)
                self.approvalsChanged()
            }
            if state.changed {
                self.agentAudit.log(active ? "\(self.agentTag) started driving (\(self.sessionPeerSummary))"
                                           : "agent \(label) stopped driving")
                self.onStatus(active ? "an agent (\(label)) is driving this Mac" : "the agent stopped driving")
            }
            let scope = self.agentAccess.scope(transportID: tid)
            engine?.sendAgentScope(control: scope.control, reason: scope.reason)
            self.textFocusWatch.refreshGateNow()
            if self.agentAccess.isAgentDriving(for: tid) {
                DispatchQueue.main.async { [weak self] in
                    self?.cancelPendingUnlock(replyState: UnlockState.failed)
                }
            }
        }
        engine.onViewerBye = { [weak self] reason in
            guard let self else { return }
            self.viewerByeSlot.record(transportID: tid, reason: reason)
            self.onStatus("viewer leaving — \(ViewerBye.describe(reason))")
        }
        engine.onViewerInfo = { [weak self, weak transport] name in
            guard let self, self.agentAccess.matches(transportID: tid),
                  let peer = transport?.peerCertificate else { return }
            self.authorizedViewers.noteDevice(peer.fingerprint, device: name)
            self.approvalsChanged()
        }
        engine.onUITreeRequest = { [weak self, weak engine, weak transport] requestID, windowID, maxNodes in
            guard let self else { return }
            if self.isScreenLockedNow || self.isSessionOffScreenNow {
                self.agentAudit.denied("UI tree", "the screen is locked or off console")
                engine?.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
                DispatchQueue.main.async { self.refreshScreenLockState() }
                return
            }
            if let denial = self.agentAccess.admitRead(transportID: tid) {
                self.agentAudit.denied("UI tree", denial.reason)
                engine?.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
                return
            }
            guard let snapshot = self.currentUITreeScopeSnapshot() else {
                self.agentAudit.denied("UI tree", "capture target is unavailable")
                engine?.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
                return
            }
            let scope = snapshot.scope
            let scopeGen = snapshot.generation
            guard scope.resolve(requestedWindowID: windowID) != .refused else {
                self.agentAudit.denied("UI tree", "window \(windowID) is outside the shared capture scope")
                engine?.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
                return
            }
            let pinnedBox = UnsafeSendableBox(self.lockStateLock.withLock { self.syncedSharedAXWindow })
            // One read at a time: each walks another app's accessibility
            // tree, which blocks that app while it answers. A viewer asks
            // once and waits for the answer, so another while one runs is
            // dropped (its asker times out).
            guard !self.uiTreeBusy else {
                self.agentAudit.denied("UI tree", "another read is still running")
                return
            }
            self.uiTreeBusy = true
            self.agentAudit.log("\(self.agentTag) read the UI tree\(windowID == 0 ? "" : " of window \(windowID)")")
            let scale = self.mappingScale, origin = self.contentOrigin
            let engineQueue = self.encodeQueue
            DispatchQueue.global(qos: .userInitiated).async { [weak self, weak transport] in
                let answer = UITreeBuilder.build(windowID: windowID, scope: scope,
                                                 pinnedWindow: pinnedBox.value, maxNodes: maxNodes) { rect in
                    CGRect(x: (rect.minX - origin.x) * scale, y: (rect.minY - origin.y) * scale,
                           width: rect.width * scale, height: rect.height * scale)
                }
                // The live engine on the same transport (an in-session geometry
                // rebuild may have swapped the engine; a new viewer must never
                // receive the previous viewer's UI tree, nor may a paused agent
                // or narrowed single-window session receive a stale tree).
                engineQueue.async { [weak self, weak transport] in
                    guard let self else { return }
                    self.uiTreeBusy = false
                    guard let live = HostControlDelivery.engine(current: self.engine,
                                                                sessionTransport: self.sessionTransport,
                                                                deliveredBy: transport) else { return }
                    if self.isScreenLockedNow || self.isSessionOffScreenNow {
                        self.agentAudit.denied("UI tree", "the screen locked or went off console while reading")
                        live.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
                        DispatchQueue.main.async { self.refreshScreenLockState() }
                        return
                    }
                    if let denial = self.agentAccess.admitRead(transportID: tid) {
                        self.agentAudit.denied("UI tree", denial.reason)
                        live.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
                        return
                    }
                    guard let current = self.currentUITreeScopeSnapshot(),
                          current.scope == scope,
                          current.generation == scopeGen else {
                        self.agentAudit.denied("UI tree", "capture scope changed while reading")
                        live.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
                        return
                    }
                    live.sendUITree(requestID: requestID, status: answer.status, json: answer.json)
                }
            }
        }
        engine.onResizeRequested = { [weak self, weak transport] requested, w, h, scale in
            guard let self else { return }
            guard self.agentAccess.matches(transportID: tid) else { return }
            // Switching this Mac's display, or adding a virtual one, changes
            // it for the person here: not for a View Only key, nor an agent
            // whose control is off. They get native; scaling the capture
            // changes only what they're sent.
            var mode = requested
            if mode == Int(GeometryMode.clientResolution) || mode == Int(GeometryMode.virtualDisplay),
               let denial = self.agentAccess.admitShare(transportID: tid) {
                self.onStatus("geometry mode \(mode) refused (\(denial.reason)) — native instead")
                mode = Int(GeometryMode.native)
            }
            self.onStatus("geometry requested: mode \(mode) \(w)×\(h) @\(scale)x")
            DispatchQueue.main.async { [weak self, weak transport] in
                guard let self, let transport, self.isLiveSession(transport) else { return }
                if mode == 3 && !self.captureModified {
                    self.onStatus("already native — proceeding")
                    self.reofferGeometryFinal(for: transport)
                } else {
                    self.applyResize(mode: mode, widthPoints: w, heightPoints: h, scale: scale, for: transport)
                }
            }
        }
        engine.onPausedChanged = { [weak self, weak transport] paused in
            guard let self else { return }
            self.applyCaptureRate(paused: paused, transport: transport)
            self.textFocusWatch.refreshGateNow()
            self.onStatus(paused ? "viewer occluded — content paused (keep-alives only)"
                                 : "viewer visible — capture at full rate")
        }
        engine.onWindowSelect = { [weak self, weak engine, weak transport] windowID in
            guard let self else { return }
            if self.isScreenLockedNow || self.isSessionOffScreenNow {
                if windowID == 0 {
                    self.onStatus("window list refused: the screen is locked or off console")
                    engine?.sendWindowList([])
                } else {
                    self.onStatus("window select \(windowID) refused: the screen is locked or off console")
                }
                DispatchQueue.main.async { self.refreshScreenLockState() }
                return
            }
            // Listing windows (id 0) shows every window, hidden ones too, so
            // only a session that could pick one gets the list (an empty one
            // otherwise, so the picker doesn't wait); picking changes what's
            // shared.
            if windowID == 0, let denial = self.agentAccess.admitShare(transportID: tid) {
                self.agentAudit.denied("window list", denial.reason)
                engine?.sendWindowList([])
                return
            }
            if windowID != 0, let denial = self.agentAccess.admit(transportID: tid,
                                                                  agentInput: self.agentAccess.isAgentDriving(for: tid)) {
                self.agentAudit.denied("window select", denial.reason)
                return
            }
            DispatchQueue.main.async { [weak self, weak transport] in
                guard let self, let transport, self.isLiveSession(transport) else { return }
                self.handleWindowSelect(windowID, for: transport)
            }
        }
        engine.onDisplaySelect = { [weak self, weak engine, weak transport] displayID, place, x, y in
            guard let self else { return }
            // The list shows, and a pick shares, displays the person at the Mac didn't choose
            // to share: not for a View Only key, nor an agent whose control is off.
            if let denial = self.agentAccess.admitShare(transportID: tid) {
                self.agentAudit.denied(displayID == 0 ? "display list" : "display select", denial.reason)
                if displayID == 0 {
                    engine?.sendDisplayList([])
                } else {
                    engine?.sendDisplaySelected(WireDisplaySelection(requestedID: displayID, status: .notOffered,
                                                                     displayID: 0))
                }
                return
            }
            if displayID != 0 {
                let isAgent = self.agentAccess.isAgentDriving(for: tid)
                if isAgent && (self.isScreenLockedNow || self.isSessionOffScreenNow) {
                    self.agentAudit.denied("display select", "agents cannot switch displays while the screen is locked or off console")
                    engine?.sendDisplaySelected(WireDisplaySelection(requestedID: displayID, status: .notNow, displayID: 0))
                    return
                }
                if let denial = self.agentAccess.admit(transportID: tid, agentInput: isAgent) {
                    self.agentAudit.denied("display select", denial.reason)
                    engine?.sendDisplaySelected(WireDisplaySelection(requestedID: displayID, status: .notNow, displayID: 0))
                    return
                }
            }
            DispatchQueue.main.async { [weak self, weak transport] in
                guard let self, let transport, self.isLiveSession(transport) else { return }
                self.handleDisplaySelect(displayID, pointer: place ? CGPoint(x: Int(x), y: Int(y)) : nil,
                                         for: transport)
            }
        }
        engine.onDisplaySnapshotRequest = { [weak self, weak transport] maxSide in
            guard let self else { return }
            if self.isScreenLockedNow || self.isSessionOffScreenNow {
                self.onStatus("display snapshots refused: the screen is locked or off console")
                DispatchQueue.main.async { self.refreshScreenLockState() }
                return
            }
            if let denial = self.agentAccess.admitShare(transportID: tid) {
                self.agentAudit.denied("display snapshots", denial.reason)
                return
            }
            DispatchQueue.main.async { [weak self, weak transport] in
                self?.sendDisplaySnapshots(maxSide: Int(maxSide), transport: transport)
            }
        }
        engine.unlockAvailable = canRemoteUnlock(peer: transport.peerCertificate)
        engine.onUnlockType = { [weak self, weak engine, weak transport] password in
            guard let self else { password.wipe(); return }
            let peer = transport?.peerCertificate
            // Enforce eligibility and reserve the single in-flight slot right
            // on `encodeQueue` so ineligible or repeated requests never queue
            // closures retaining password bytes on `main`.
            let agentInvolved = self.authorizedViewers.isAgentPeer(peer) || self.agentAccess.isAgentDriving(for: tid)
            guard self.canRemoteUnlock(peer: peer), !self.agentAccess.isAgentDriving(for: tid),
                  self.agentAccess.admit(transportID: tid, agentInput: false) == nil else {
                password.wipe()
                let why = agentInvolved ? "agents cannot unlock this Mac"
                    : (self.agentAccess.admit(transportID: tid, agentInput: false)?.reason ?? "not permitted")
                if agentInvolved { self.agentAudit.denied("unlock", why) }
                self.onStatus("unlock request: refused (\(why)), nothing typed")
                engine?.sendUnlockState(UnlockState.failed)
                return
            }
            let validUTF8 = password.withUnsafeBytes { UnlockPasswordValidation.isValidUTF8($0) }
            guard validUTF8 else {
                password.wipe()
                self.onStatus("unlock request: invalid password text, nothing typed")
                engine?.sendUnlockState(UnlockState.failed)
                return
            }
            let reserved = self.lockStateLock.withLock { () -> Bool in
                guard !self.unlockSlotBusy else { return false }
                self.unlockSlotBusy = true
                return true
            }
            guard reserved else {
                password.wipe()
                self.onStatus("unlock request: another request is already waiting; ignored")
                return
            }
            let deliveredTransport = transport
            DispatchQueue.main.async { [weak self, weak deliveredTransport] in
                guard let self else { password.wipe(); return }
                guard let deliveredTransport, self.isLiveSession(deliveredTransport) else {
                    password.wipe()
                    self.releaseUnlockSlot()
                    return
                }
                let livePeer = deliveredTransport.peerCertificate
                let liveAgent = self.authorizedViewers.isAgentPeer(livePeer) || self.agentAccess.isAgentDriving(for: tid)
                guard self.canRemoteUnlock(peer: livePeer), !self.agentAccess.isAgentDriving(for: tid),
                      self.agentAccess.admit(transportID: tid, agentInput: false) == nil else {
                    password.wipe()
                    self.releaseUnlockSlot()
                    let why = liveAgent ? "agents cannot unlock this Mac"
                        : (self.agentAccess.admit(transportID: tid, agentInput: false)?.reason ?? "not permitted")
                    if liveAgent { self.agentAudit.denied("unlock", why) }
                    self.onStatus("unlock request: refused (\(why)), nothing typed")
                    self.replyUnlock(UnlockState.failed, to: deliveredTransport)
                    return
                }
                self.typeUnlockPassword(password, for: deliveredTransport)
            }
        }
        engine.onWindowControl = { [weak self, weak transport] action, width, height in
            guard let self, self.agentAccess.matches(transportID: tid) else { return }
            if action == WindowAction.endSession {
                if let denial = self.agentAccess.admitShare(transportID: tid) {
                    self.agentAudit.denied("window end-session", denial.reason)
                    return
                }
                if self.agentAccess.isAgentDriving(for: tid) {
                    if self.isScreenLockedNow || self.isSessionOffScreenNow {
                        self.agentAudit.denied("window end-session", "agents cannot broaden window capture while locked or off console")
                        return
                    }
                    if let denial = self.agentAccess.admit(transportID: tid, agentInput: true) {
                        self.agentAudit.denied("window end-session", denial.reason)
                        return
                    }
                }
            } else {
                if self.isScreenLockedNow || self.isSessionOffScreenNow {
                    self.onStatus("window control \(action) ignored: the screen is locked or off console")
                    DispatchQueue.main.async { self.refreshScreenLockState() }
                    return
                }
                if let denial = self.agentAccess.admit(transportID: tid,
                                                       agentInput: self.agentAccess.isAgentDriving(for: tid)) {
                    self.agentAudit.denied("window control", denial.reason)
                    return
                }
            }
            DispatchQueue.main.async { [weak self, weak transport] in
                guard let self, let transport, self.isLiveSession(transport) else { return }
                self.handleWindowControl(action, width: Int(width), height: Int(height), for: transport)
            }
        }
        engine.onViewerLog = { [weak self] name, offset, total, data in
            guard let self, self.agentAccess.matches(transportID: tid) else { return }
            self.logInbox.receive(name: name, offset: Int(offset), total: Int(total), data: data) { [weak self] text in
                self?.onStatus(text)
            }
        }
        engine.onScalePressureConstrained = { [weak self, weak engine, weak transport] in
            let why = engine?.scaleReason ?? ""
            DispatchQueue.main.async { [weak self, weak transport] in
                guard let self, self.isLiveSession(transport) else { return }
                self.handleScalePressureConstrained(why: why)
            }
        }
        engine.onLinkRoomForFullResolution = { [weak self, weak engine, weak transport] in
            let why = engine?.scaleReason ?? ""
            DispatchQueue.main.async { [weak self, weak transport] in
                guard let self, self.isLiveSession(transport) else { return }
                self.handleScaleRecovery(why: why)
            }
        }
        if let recovery = autoScaleRecovery {
            engine.armScaleRecovery(fullPixels: recovery.pixels, holdUS: recovery.holdUS)
        }
        engine.onVideoEncoderStalled = { [weak self] codec, continues in
            let name = VideoCodec.name(codec)
            DispatchQueue.main.async {
                self?.onStatus(continues
                    ? "\(name) encoder stopped answering — other video codecs for the rest of this session"
                    : "\(name) encoder stopped answering — lossless tiles for the rest of this session")
            }
        }
        // Terminal engine failure: end the transport; its terminal state
        // (identity-checked on main) tears the session down.
        engine.onFailed = { [weak self, weak transport] reason in
            self?.onStatus("session failed — \(reason)")
            transport?.cancel()
        }
        return engine
    }

    /// Auto-scale (main thread): halve the capture under sustained severe
    /// link pressure — fewer pixels shrink video bitrate and settle size
    /// together. One rung, latched for the session: native
    /// restores on disconnect (the captureModified grace path), never
    /// mid-session. Uses the in-session renegotiation (re-HELLO, no
    /// reconnect). Full-display sessions only (window sessions are already
    /// small and host-authoritative over their geometry).
    private func handleScalePressureConstrained(why: String) {
        guard isRunning, singleWindowID == 0 else { return }
        guard !autoScaledDown else { return }          // already down a rung
        guard captureWidth >= 1920 else { return }     // too small to be worth halving
        autoScaledDown = true
        captureModified = true // disconnect grace restores to native
        if autoScaleRecovered { autoScaleRecoverHoldS = min(autoScaleRecoverHoldS * 2, 960) } // it flapped
        autoScaleFull = (captureWidth, captureHeight, pixelScale)
        let recovery = (pixels: captureWidth * captureHeight, holdUS: autoScaleRecoverHoldS * 1_000_000)
        encodeQueue.async { [weak self] in self?.autoScaleRecovery = recovery }
        let pw = (captureWidth / 2) & ~1
        let ph = (captureHeight / 2) & ~1
        onStatus("link constrained (\(why)) — auto-scaling capture to \(pw)×\(ph) (back up unless the link "
                 + "shows it's thin, after \(autoScaleRecoverHoldS) s at least)")
        restartCapture(pixelWidth: pw, pixelHeight: ph, pointScale: pixelScale / 2,
                       origin: contentOrigin, inSession: true, atRung: true)
    }

    /// Main thread. The halved capture's engine saw nothing saying the link
    /// is too thin for the full capture (§4.9, `ScaleRecovery`): back to
    /// it, in session. If it is, the rung comes down again, held longer.
    private func handleScaleRecovery(why: String) {
        guard isRunning, autoScaledDown, singleWindowID == 0, let full = autoScaleFull else { return }
        autoScaledDown = false
        autoScaleFull = nil
        autoScaleRecovered = true
        encodeQueue.async { [weak self] in self?.autoScaleRecovery = nil }
        onStatus("no sign of a thin link (\(why)) — capture back to \(full.width)×\(full.height)")
        restartCapture(pixelWidth: full.width, pixelHeight: full.height, pointScale: full.pointScale,
                       origin: contentOrigin, inSession: true)
    }

    /// In-session geometry change (§4.10): rebuild the engine at new
    /// dimensions on the SAME transport (no reconnect). Seeds nextFrameSeq
    /// from the outgoing engine so the LWW domain stays monotonic across the
    /// swap, then re-HELLOs the viewer with the new size (it reconfigures its
    /// canvas in place). encodeQueue only.
    private func reconfigureEngineInSession(width: Int, height: Int) {
        guard let transport = sessionTransport else { return }
        engineAwaitsFrame = nil
        engineStartPending = false
        let seed = engine?.currentFrameSeq ?? 1
        let newEngine = makeEngine(on: transport, width: width, height: height, startFrameSeq: seed)
        if let engine { newEngine.continueSession(from: engine) }
        engine = newEngine
        DispatchQueue.main.async { [weak self] in
            self?.captureWidth = width
            self?.captureHeight = height
        }
        newEngine.start(nowUS: MonotonicClock.nowUS) // HELLO at the new dims
        onStatus("in-session geometry → \(width)×\(height) (seq \(seed))")
    }

    /// Main thread. A new viewer session. Anything left of a previous one
    /// is torn down first — the server only hands us a new transport after
    /// the old one ended (or was superseded while still establishing), so
    /// this also cancels its tick timer, which would otherwise pile up (one
    /// more 10 ms timer per reconnect, all ticking the engine).
    private func adopt(_ transport: QUICTransport) {
        guard isListening else {
            transport.cancel()
            return
        }
        endSession()
        refreshScreenLockState()
        let adoptedTID = ObjectIdentifier(transport)
        self.transport = transport
        lockStateLock.withLock { syncedLiveTransportID = adoptedTID }
        endedHere = false
        // Capture starts with the session (it's idle while nobody watches); a viewer back
        // within the grace finds it still running.
        pendingCaptureStop?.cancel()
        pendingCaptureStop = nil
        if !isRunning { beginCapture() }
        encodeQueue.async { [weak self] in
            guard let self else { return }
            self.sessionTransport = transport
            self.viewerByeSlot.clear()
            if self.frameWidth > 0 {
                // The engine must match the frames actually arriving.
                self.engine = self.makeEngine(on: transport, width: self.frameWidth, height: self.frameHeight,
                                              startFrameSeq: 1)
            } else {
                // Capture is starting: the engine is made at its first frame (drain).
                self.engineAwaitsFrame = transport
                self.engineStartPending = false
                self.engineAwaitedSinceUS = MonotonicClock.nowUS
            }
        }
        // Clipboard sync is session-scoped (one timer), not per engine rebuild.
        startClipboardSync { [weak self, weak transport] fmt, data in
            guard let self else { return }
            // Not to a View Only key, nor an agent whose control is off, nor while locked/off-console.
            guard !self.isScreenLockedNow, !self.isSessionOffScreenNow,
                  self.agentAccess.admitShare(transportID: adoptedTID) == nil else { return }
            self.encodeQueue.async { [weak self, weak transport] in
                guard let self,
                      let live = HostControlDelivery.engine(current: self.engine,
                                                            sessionTransport: self.sessionTransport,
                                                            deliveredBy: transport),
                      !self.isScreenLockedNow,
                      !self.isSessionOffScreenNow,
                      self.agentAccess.admitShare(transportID: adoptedTID) == nil else { return }
                live.sendClipboard(format: fmt, data: data)
            }
        }
        // Route control through HostControlDelivery (not a bare self.engine) so
        // an in-session geometry rebuild swaps the engine transparently while
        // delayed bytes from a superseded transport are dropped before any
        // deframer or handler sees them.
        transport.onControl = { [weak self, weak transport] data in
            guard let self else { return }
            // Stamp ARRIVAL, on the transport queue: read after the hop, a
            // message that lands during a slow encode tick (a cold start,
            // a keyframe) would be timed at the tick's end — ACK delay and
            // SRTT samples inflated by host CPU time, which the governor and
            // auto-scale read as a congested path.
            let arrivedUS = MonotonicClock.nowUS
            self.encodeQueue.async { [weak self, weak transport] in
                guard let self,
                      let engine = HostControlDelivery.engine(current: self.engine,
                                                              sessionTransport: self.sessionTransport,
                                                              deliveredBy: transport) else { return }
                let wasRunning = engine.state == .running
                engine.handleControl(data, nowUS: arrivedUS)
                if !wasRunning && engine.state == .running {
                    self.onStatus("handshake complete — streaming to viewer")
                    self.textFocusWatch.refreshGateNow()
                    // a display pick's answer, then the list, once its rebuilt session runs
                    if let answer = self.pendingDisplaySelected {
                        self.pendingDisplaySelected = nil
                        engine.sendDisplaySelected(answer)
                        self.onStatus("display pick \(answer.requestedID) answered: sharing display \(answer.displayID) "
                                      + "at \(answer.x),\(answer.y) \(answer.width)×\(answer.height) pt, picture "
                                      + "\(answer.pictureWidth)×\(answer.pictureHeight)")
                    }
                    if self.pendingDisplayListAfterSwitch {
                        self.pendingDisplayListAfterSwitch = false
                        DispatchQueue.main.async { [weak self, weak transport] in
                            guard let self, let transport, self.isLiveSession(transport) else { return }
                            self.sendDisplayList(for: transport)
                        }
                    }
                }
            }
        }
        transport.onVideoReset = { [weak self, weak transport] in
            guard let self else { return }
            self.encodeQueue.async { [weak self, weak transport] in
                guard let self else { return }
                HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                           deliveredBy: transport)?.videoChannelReset()
            }
        }
        transport.onState = { [weak self, weak transport] state in
            switch state {
            case .failed, .cancelled:
                self?.lockStateLock.withLock {
                    if self?.syncedLiveTransportID == adoptedTID {
                        self?.syncedLiveTransportID = nil
                    }
                }
            case .connecting, .ready:
                break
            }
            DispatchQueue.main.async {
                guard let self, let transport, self.transport === transport else { return }
                self.transportStateChanged(state)
            }
        }
        transport.start()

        let timer = DispatchSource.makeTimerSource(queue: encodeQueue)
        timer.schedule(deadline: .now(), repeating: .milliseconds(10))
        // Handshake deadline + PONG liveness (package logic, tested there);
        // timer handler only, i.e. encodeQueue.
        var watchdog = HostSessionWatchdog()
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            guard let engine = self.engine else {
                // Capture hasn't delivered a frame for this session (the display won't
                // wake, capture failed): end it under the viewer's own handshake deadline.
                if self.engineAwaitsFrame != nil,
                   MonotonicClock.nowUS &- self.engineAwaitedSinceUS > Self.firstFrameDeadlineUS {
                    self.engineAwaitsFrame = nil
                    self.engineStartPending = false
                    self.resetSessionFromTimer("no frame from capture in \(Self.firstFrameDeadlineUS / 1_000_000) s — session reset")
                }
                return
            }
            let now = MonotonicClock.nowUS
            engine.tick(nowUS: now)
            self.drainPendingWhileStatic(nowUS: now)
            self.publishCursorState(engine)
            if case let .reset(reason) = watchdog.check(engine, nowUS: now) {
                self.resetSessionFromTimer("\(reason) — session reset")
            }
        }
        timer.resume()
        tickTimer = timer
    }

    /// How long a new session waits for capture's first frame (under the viewer's 15 s
    /// handshake deadline, `Session.handshakeTimeoutUS`).
    static let firstFrameDeadlineUS: UInt64 = 10_000_000

    /// encodeQueue (tick timer). The transport's resulting terminal state
    /// runs the normal teardown on main.
    private func resetSessionFromTimer(_ status: String) {
        engine = nil
        DispatchQueue.main.async { [weak self] in
            self?.server?.resetSession()
            self?.onStatus(status)
        }
    }

    /// Main thread; identity-checked by the caller (the live transport).
    private func transportStateChanged(_ state: TransportState) {
        switch state {
        case .ready:
            refreshScreenLockState()
            guard let activeTransport = transport else { return }
            let activeTID = ObjectIdentifier(activeTransport)
            // If this transport was already locally disconnected during the
            // handshake, cancel it directly (leaving `self.transport` intact so
            // `.cancelled` runs normal teardown and schedules idle capture stop).
            if disconnectingTransportID == activeTID {
                activeTransport.revokeMedia()
                activeTransport.cancel()
                return
            }
            // Require a current approval entry atomically at `.ready`: a key
            // revoked between TLS verification and `.ready` must never start a
            // session. Cancel directly (leaving `self.transport` intact) so
            // `.cancelled` runs teardown and stops idle capture.
            guard let peer = activeTransport.peerCertificate,
                  let entry = authorizedViewers.entry(for: peer.fingerprint) else {
                onStatus("viewer approval revoked before session became ready — disconnecting")
                disconnectingTransportID = activeTID
                activeTransport.revokeMedia()
                activeTransport.cancel()
                return
            }
            if pendingLock == nil {
                lockedWhenViewerArrived = isScreenLockedNow
            }
            pendingDisplayRestore?.cancel()
            pendingDisplayRestore = nil
            pendingLock?.cancel()
            pendingLock = nil
            viewerSessionLive = true
            disconnectingTransportID = nil
            disconnectingMeta = nil
            holdDisplayAwake(true)
            // The session's policy is in place before the engine starts: the
            // engine acts on input only after the HELLO it is about to send
            // is answered, and finds the policy loaded.
            let isAgent = entry.isAgent || peer.isAgent
            agentAccess.beginSession(transportID: activeTID, peer: peer,
                                     viewOnly: entry.viewOnly, isAgent: isAgent)
            // If a prior session ended because its shared window closed (so
            // `singleWindowID` was cleared while `savedDisplayFilter` waited
            // for teardown), restore full-display capture before starting the
            // new session so we never retry the dead window filter.
            var awaitingRebuiltCapture = false
            if singleWindowID == 0, let display = savedDisplayFilter {
                savedDisplayFilter = nil
                if let vd = virtualDisplay {
                    awaitingRebuiltCapture = true
                    virtualDisplayRequestGen &+= 1
                    shareVirtualDisplayWhenReady(vd, attempt: 0, generation: virtualDisplayRequestGen,
                                                 for: activeTransport)
                } else {
                    lastFilter = display
                    if isRunning {
                        let scale = CGFloat(display.pointPixelScale)
                        let pw = max(2, Int(display.contentRect.width * scale)) & ~1
                        let ph = max(2, Int(display.contentRect.height * scale)) & ~1
                        let clamped = CaptureGeometry.clamp(pw, ph)
                        pixelScale = scale * clamped.factor
                        contentOrigin = display.contentRect.origin
                        captureWidth = clamped.w
                        captureHeight = clamped.h
                        if capture.restart(filter: display, width: clamped.w, height: clamped.h) {
                            awaitingRebuiltCapture = true
                        }
                    }
                }
            }
            // Capture died while nobody watched (display slept, screen
            // locked): the display is waking now — try again right away.
            if isRunning && !awaitingRebuiltCapture { capture.retryNow() }
            let connectedUS = MonotonicClock.nowUS
            encodeQueue.async { [weak self, weak activeTransport] in
                guard let self, let activeTransport, self.sessionTransport === activeTransport else { return }
                self.viewerConnectedUS = connectedUS
                if awaitingRebuiltCapture {
                    self.lastFrame = nil
                    self.frameWidth = 0
                    self.frameHeight = 0
                    self.engine = nil
                    self.engineAwaitsFrame = activeTransport
                    self.engineStartPending = true
                    self.engineAwaitedSinceUS = MonotonicClock.nowUS
                } else if let engine = HostControlDelivery.engine(current: self.engine,
                                                                  sessionTransport: self.sessionTransport,
                                                                  deliveredBy: activeTransport) {
                    let locked = self.isScreenLockedNow
                    engine.setHostNotice(self.effectiveHostNotice(locked: locked))
                    engine.unlockAvailable = self.canRemoteUnlock(peer: activeTransport.peerCertificate)
                    if locked {
                        engine.extraHelloCaps &= ~WireCaps.windowList
                    } else {
                        engine.extraHelloCaps |= WireCaps.windowList
                    }
                    engine.start(nowUS: MonotonicClock.nowUS)
                } else if self.engineAwaitsFrame === activeTransport {
                    self.engineStartPending = true // HELLO as the first frame makes the engine
                }
            }
            viewerConnectedAt = Date()
            phase = .viewerConnected
            authorizedViewers.noteSeen(peer.fingerprint, kind: peer.isAgent ? .agent : .viewer,
                                       address: activeTransport.remoteAddress)
            approvalsChanged()
            if isAgent { agentAudit.log("agent connected (\(sessionPeerSummary))") }
            onStatus(isAgent ? "agent connected" : "viewer connected")
            textFocusWatch.sessionStarted()
        case .failed, .cancelled:
            let closingTransport = transport
            let closingID = closingTransport.map(ObjectIdentifier.init)
            let reason = closingTransport?.lastFailReason ?? ""
            let closedCleanly = closingTransport?.peerClosedCleanly ?? false
            let hadSession = viewerSessionLive
            let here = endedHere
            endedHere = false
            viewerSessionLive = false
            disconnectingTransportID = nil
            let meta = (disconnectingMeta?.id == closingID) ? disconnectingMeta : nil
            disconnectingMeta = nil
            viewerConnectedAt = nil
            let wasAgentActive = meta?.agentActive ?? agentAccess.snapshot.agentActive
            if wasAgentActive { agentAudit.log("\(meta?.agentTag ?? agentTag) disconnected") }
            // A headless agent leaving isn't the person walking away: no lock.
            let agentLeft = meta?.isSessionAgent
                ?? closingID.map { agentAccess.isSessionAgent(for: $0) }
                ?? agentAccess.sessionIsAgent
            agentAccess.endSession(transportID: closingID)
            if isListening { phase = .listening }
            holdDisplayAwake(false)
            endSession()
            server?.resetSession()
            onStatus("viewer disconnected" + (reason.isEmpty ? "" : " — \(reason)"))
            // Decide after the engine has read everything that arrived: its
            // VIEWER_BYE recorded on `encodeQueue` ahead of `endSession()`'s
            // cleanup block; consume that retiring transport's reason here.
            encodeQueue.async { [weak self] in
                let bye = self?.viewerByeSlot.consume(for: closingID)
                DispatchQueue.main.async {
                    // A viewer back meanwhile cancels both anyway.
                    guard let self, !self.viewerSessionLive else { return }
                    let onPurpose = here || ViewerBye.leftOnPurpose(bye: bye, closedCleanly: closedCleanly)
                    if self.isRunning { self.scheduleDisplayRestore(clean: onPurpose) }
                    if self.isListening && hadSession && !agentLeft && !here {
                        self.scheduleLockAfterDisconnect(clean: onPurpose)
                    }
                    // Nobody watching: capture stops (unless a trace is being recorded).
                    if self.isRunning { self.scheduleCaptureStop(clean: onPurpose) }
                }
            }
        case .connecting:
            break
        }
    }

    /// Main thread. Drop the current session's transport, timer, and engine.
    private func endSession() {
        cancelPendingUnlock()
        textFocusWatch.sessionEnded()
        viewerWantsDisplayList = false
        displaySwitchInProgress = false
        disconnectingTransportID = nil
        disconnectingMeta = nil
        virtualDisplayRequestGen &+= 1
        tickTimer?.cancel()
        tickTimer = nil
        cursorImageTimer?.invalidate()
        cursorImageTimer = nil
        capture.setShowsCursor(true)
        logInbox.endSession()
        let ending = transport
        if let ending {
            agentAccess.endSession(transportID: ObjectIdentifier(ending))
        }
        transport = nil
        lockStateLock.withLock { syncedLiveTransportID = nil }
        ending?.cancel() // no-op if it already ended
        encodeQueue.async { [weak self] in
            self?.releaseHeldInput()
            self?.engine = nil
            self?.sessionTransport = nil
            self?.engineAwaitsFrame = nil
            self?.engineStartPending = false
            self?.pendingDisplaySelected = nil
            self?.pendingDisplayListAfterSwitch = false
        }
    }

    // MARK: - §7 recorder (host-side flag)

    private func record(frame: UnsafeRawBufferPointer, bytesPerRow: Int,
                        width: Int, height: Int, rects: [DirtyRect], nowUS: UInt64) {
        guard recordingArmed else { return }
        // The trace format has one geometry per file: on a geometry change
        // mid-recording (RESIZE, window pick, auto-scale, native restore),
        // close this file and continue in a new one.
        if let current = recorder, current.header.width != width || current.header.height != height {
            closeRecorder(status: "geometry changed — trace saved: \(recordName); continuing in a new file")
        }
        if recorder == nil {
            // Application Support/Glass Act/traces avoids the Desktop/Documents folder-access TCC
            // prompts that silently eat writes from Xcode-launched builds.
            let dir = AppPaths.dataDirectory.appendingPathComponent("traces")
            let name = "glassact-\(Int(Date().timeIntervalSince1970)).scap"
            do {
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                // raw to disk, compressed once the capture stops: a 5K frame of video takes ~55 ms of
                // LZ4, and this queue dropping frames meanwhile would thin the trace to ~15 a second
                let raw = dir.appendingPathComponent(name).deletingPathExtension()
                    .appendingPathExtension(ScapRawWriter.fileExtension)
                recorder = try ScapRawWriter(url: raw, width: width, height: height)
                recordRaw = raw
                recordName = name
                onStatus("recording \(name)")
            } catch {
                disarmRecording(reason: "recording failed to start: \(error)")
                return
            }
        }
        guard let recorder else { return }
        if recorder.frameCount % 60 == 59, !recorder.hasRoomToFinish {
            disarmRecording(reason: "recording stopped, the disk is nearly full — trace saved: \(recordName)")
            return
        }
        do {
            try recorder.appendFrame(timestampUS: nowUS, dirtyRects: rects, frame: frame, bytesPerRow: bytesPerRow)
        } catch {
            disarmRecording(reason: "recording failed mid-trace (frame \(recorder.frameCount)): \(error)")
        }
    }

    /// encodeQueue only.
    private func disarmRecording(reason: String) {
        recordingArmed = false
        DispatchQueue.main.async {
            self.isRecording = false
            self.stopCaptureIfIdle() // the recording may have been all that wanted frames
        }
        closeRecorder(status: reason)
    }
}

/// Where the screen changes: SCK dirty rects over a status interval,
/// tallied by tile-aligned box, so a status line can say "the 128×64 box at
/// (2752,40) changed 60 times" — a clock, a spinner, a blinking caret —
/// instead of leaving an idle session's traffic unexplained. Telemetry
/// only, off the pixel path (a few rects per frame). encodeQueue only.
struct ChangeHotspots {
    private var counts: [UInt64: Int] = [:]
    private var framesChanged = 0
    private var framesTotal = 0
    private var framesNoRects = 0
    private var verdicts: [String: Int] = [:]

    mutating func note(_ rects: [DirtyRect]?, verdict: FrameInfo.DirtyRectVerdict) {
        framesTotal += 1
        guard let rects else {
            framesNoRects += 1
            verdicts[verdict.rawValue, default: 0] += 1
            return
        }
        guard !rects.isEmpty else { return }
        framesChanged += 1
        for r in rects where r.width > 0 && r.height > 0 {
            let ts = TileGrid.tileSize
            let c0 = UInt64(max(0, r.x) / ts), r0 = UInt64(max(0, r.y) / ts)
            let c1 = UInt64(max(0, r.x + r.width - 1) / ts), r1 = UInt64(max(0, r.y + r.height - 1) / ts)
            counts[c0 | r0 << 16 | c1 << 32 | r1 << 48, default: 0] += 1
        }
    }

    /// "changes 57/120 frames: 60× 128×64@2752,40 · 12× 64×64@320,1600" — the
    /// three most frequent boxes (canvas px) — then clears the tally.
    mutating func summaryAndReset() -> String {
        defer {
            counts.removeAll(keepingCapacity: true)
            framesChanged = 0
            framesTotal = 0
            framesNoRects = 0
            verdicts.removeAll(keepingCapacity: true)
        }
        guard framesTotal > 0 else { return "changes: no frames" }
        let why = verdicts.sorted { $0.value > $1.value }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")
        if framesNoRects == framesTotal { return "changes: no dirty rects (\(why))" }
        let noRects = framesNoRects > 0 ? " · no-rect frames: \(why)" : ""
        guard framesChanged > 0 else { return "changes: none" + noRects }
        let ts = TileGrid.tileSize
        let top = counts.sorted { $0.value > $1.value }.prefix(3).map { key, n -> String in
            let c0 = Int(key & 0xFFFF), r0 = Int(key >> 16 & 0xFFFF)
            let c1 = Int(key >> 32 & 0xFFFF), r1 = Int(key >> 48 & 0xFFFF)
            return "\(n)× \((c1 - c0 + 1) * ts)×\((r1 - r0 + 1) * ts)@\(c0 * ts),\(r0 * ts)"
        }
        return "changes \(framesChanged)/\(framesTotal) frames: " + top.joined(separator: " · ") + noRects
    }
}
