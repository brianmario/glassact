import GlassActWire

/// Single-window mode + Host screen-lock state machine (§4.10).
/// Pure value type so every connect / lock / unlock / pick / re-lock /
/// session-off-screen transition is unit-tested in `SessionTests` while
/// `ViewerApp` stays thin wiring.
public struct SingleWindowFlow: Equatable, Sendable {
    /// What the Viewer should display over the canvas, if anything.
    public enum CanvasBanner: Equatable, Sendable {
        /// Centered over a frozen picture (`HostNotice.sessionOffScreen`).
        case sessionOffScreen
        /// Non-blocking top banner over the Lock Screen (`HostNotice.screenLocked`
        /// while the user wants single-window mode).
        case unlockToChooseWindow
    }

    /// Actions the Viewer app should perform after an event.
    public enum Action: Equatable, Sendable {
        /// Ask the host for its pickable windows (`WINDOW_SELECT(0)`), showing the
        /// Connect window's choosing-window state (and closing any temporary canvas).
        case requestWindowList(closeTemporaryCanvas: Bool)
        /// Present the full-display canvas once its first picture arrives.
        case presentFullDisplay(closeExistingCanvas: Bool)
        /// Present the picked single window once its first picture arrives.
        case presentPickedWindow
        /// Close an open window picker (e.g. the host locked while it was open).
        case closeWindowPicker
        /// Update the canvas banner (nil clears it).
        case updateBanner(CanvasBanner?)
    }

    /// The user chose "One Window" for this session; stays true across temporary
    /// full-display Lock Screen interludes.
    public private(set) var userChoseSingleWindow = false
    /// Currently presenting (or waiting to pick/present) a single window.
    public private(set) var sharingSingleWindow = false
    /// Picked window ID (0 = none picked yet, or reverted to Lock Screen).
    public private(set) var selectedWindowID: UInt32 = 0
    /// Waiting for `WINDOW_LIST` from the host for our picker.
    public private(set) var windowListRequested = false
    /// The picker window is currently open.
    public private(set) var pickerOpen = false
    /// Waiting for the host to unlock (`HOST_NOTICE(none)`) so we can open the picker.
    public private(set) var awaitingUnlockForPicker = false
    /// Host sent `screenLocked` then `none` before `sessionConfigured` polled.
    private var unlockedBeforeConfigure = false
    /// Last `HostNotice` code received from the host.
    public private(set) var hostNotice: UInt8 = HostNotice.none
    /// Whether the session's initial `HELLO` has configured the canvas.
    public private(set) var configured = false

    public init() {}

    /// Current banner to show on the canvas, if any.
    public var banner: CanvasBanner? {
        switch hostNotice {
        case HostNotice.sessionOffScreen:
            return .sessionOffScreen
        case HostNotice.screenLocked where userChoseSingleWindow:
            return .unlockToChooseWindow
        default:
            return nil
        }
    }

    /// Start (or redial) a session. Keeps `selectedWindowID` across an automatic
    /// redial when still in single-window mode; `reset()` clears it on deliberate end.
    public mutating func beginSession(singleWindow: Bool) {
        userChoseSingleWindow = singleWindow
        if !singleWindow { selectedWindowID = 0 }
        sharingSingleWindow = singleWindow
        windowListRequested = false
        pickerOpen = false
        awaitingUnlockForPicker = false
        unlockedBeforeConfigure = false
        hostNotice = HostNotice.none
        configured = false
    }

    /// The connection dropped and will redial: clear per-connection transient state.
    public mutating func connectionLost() {
        windowListRequested = false
        pickerOpen = false
        awaitingUnlockForPicker = false
        unlockedBeforeConfigure = false
        hostNotice = HostNotice.none
        configured = false
    }

    /// Session ended (Cancel, Disconnect, Host ended session, etc.).
    public mutating func reset() {
        self = SingleWindowFlow()
    }

    /// The initial `HELLO` configured the canvas.
    public mutating func sessionConfigured(hostSupportsWindowList: Bool) -> [Action] {
        configured = true
        if userChoseSingleWindow && selectedWindowID == 0 {
            if (hostSupportsWindowList || unlockedBeforeConfigure) && hostNotice != HostNotice.screenLocked {
                unlockedBeforeConfigure = false
                sharingSingleWindow = true
                windowListRequested = true
                return [.requestWindowList(closeTemporaryCanvas: false)]
            }
            // Either the host is locked (omitted `WireCaps.windowList`; `HOST_NOTICE(screenLocked)`
            // already arrived or arrives 1 RTT later) or doesn't support window sharing.
            sharingSingleWindow = false
            if hostNotice == HostNotice.screenLocked {
                awaitingUnlockForPicker = true
            }
            return [.presentFullDisplay(closeExistingCanvas: false), .updateBanner(banner)]
        }
        if hostNotice == HostNotice.screenLocked && userChoseSingleWindow {
            // Reconnected after a pick to a now-locked host.
            selectedWindowID = 0
            sharingSingleWindow = false
            awaitingUnlockForPicker = true
            return [.presentFullDisplay(closeExistingCanvas: false), .updateBanner(banner)]
        }
        sharingSingleWindow = userChoseSingleWindow && selectedWindowID != 0
        return [sharingSingleWindow ? .presentPickedWindow : .presentFullDisplay(closeExistingCanvas: false)]
    }

    /// `WINDOW_LIST` arrived from the host. Returns true if the picker should open.
    public mutating func receivedWindowList() -> Bool {
        guard windowListRequested, hostNotice != HostNotice.screenLocked else { return false }
        windowListRequested = false
        pickerOpen = true
        return true
    }

    /// The user chose a window in the picker.
    public mutating func pickedWindow(_ id: UInt32) {
        pickerOpen = false
        windowListRequested = false
        selectedWindowID = id
        sharingSingleWindow = true
        awaitingUnlockForPicker = false
    }

    /// The user cancelled the picker.
    public mutating func cancelledPicker() {
        pickerOpen = false
        windowListRequested = false
    }

    /// An in-session `HELLO` reconfigured the canvas (`onGeometryChanged`).
    /// Returns an action only when no canvas is open yet and we should wait for
    /// the picked window's first real frame.
    public func receivedGeometryChanged(canvasOpen: Bool) -> Action? {
        guard !canvasOpen else { return nil }
        guard !windowListRequested, !pickerOpen else { return nil }
        if selectedWindowID != 0 && sharingSingleWindow {
            return .presentPickedWindow
        }
        return nil
    }

    /// `HOST_NOTICE` arrived from the host.
    public mutating func receivedHostNotice(_ code: UInt8, canvasOpen: Bool) -> [Action] {
        guard code == HostNotice.none
                || code == HostNotice.sessionOffScreen
                || code == HostNotice.screenLocked else {
            return []
        }
        let previous = hostNotice
        hostNotice = code
        switch code {
        case HostNotice.screenLocked:
            guard userChoseSingleWindow else {
                // Full-display mode: no lock overlay (also clears any prior sessionOffScreen notice).
                return [.updateBanner(nil)]
            }
            unlockedBeforeConfigure = false
            awaitingUnlockForPicker = true
            let wasShowingPickedWindow = selectedWindowID != 0 && canvasOpen
            let hadPickerOrRequest = pickerOpen || windowListRequested
            let hadSelectedWindow = selectedWindowID != 0
            selectedWindowID = 0
            sharingSingleWindow = false
            windowListRequested = false
            var actions: [Action] = []
            if pickerOpen {
                pickerOpen = false
                actions.append(.closeWindowPicker)
            }
            if wasShowingPickedWindow {
                actions.append(.presentFullDisplay(closeExistingCanvas: true))
            } else if configured && !canvasOpen && (hadPickerOrRequest || hadSelectedWindow || previous != HostNotice.screenLocked) {
                actions.append(.presentFullDisplay(closeExistingCanvas: false))
            }
            actions.append(.updateBanner(.unlockToChooseWindow))
            return actions

        case HostNotice.none:
            if userChoseSingleWindow && awaitingUnlockForPicker {
                awaitingUnlockForPicker = false
                selectedWindowID = 0
                if !configured {
                    unlockedBeforeConfigure = true
                    return [.updateBanner(nil)]
                }
                sharingSingleWindow = true
                windowListRequested = true
                return [.updateBanner(nil), .requestWindowList(closeTemporaryCanvas: true)]
            }
            return [.updateBanner(nil)]

        case HostNotice.sessionOffScreen:
            // Preserve `awaitingUnlockForPicker`: if the Mac was locked and another
            // user fast-user-switched in, unlocking later will deliver `none`.
            return [.updateBanner(.sessionOffScreen)]

        default:
            return []
        }
    }
}
