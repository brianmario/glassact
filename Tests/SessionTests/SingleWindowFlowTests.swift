import Testing
import GlassActSession
import GlassActWire

/// Single-window mode + Host screen-lock UX flow (`SingleWindowFlow`, §4.10).
@Suite struct SingleWindowFlowTests {
    @Test func unlockedSingleWindowConnectToPick() {
        var flow = SingleWindowFlow()
        flow.beginSession(singleWindow: true)
        #expect(flow.userChoseSingleWindow)

        let configured = flow.sessionConfigured(hostSupportsWindowList: true)
        #expect(configured == [.requestWindowList(closeTemporaryCanvas: false)])
        #expect(flow.windowListRequested)

        // Unrelated display geometry change while loading the list must not open a canvas.
        #expect(flow.receivedGeometryChanged(canvasOpen: false) == nil)

        let opened = flow.receivedWindowList()
        #expect(opened)
        #expect(flow.pickerOpen && !flow.windowListRequested)
        // Duplicate/unsolicited list (e.g. an agent's) is ignored once picker is open.
        let duplicate = flow.receivedWindowList()
        #expect(!duplicate)
        #expect(flow.receivedGeometryChanged(canvasOpen: false) == nil)

        flow.pickedWindow(42)
        #expect(flow.selectedWindowID == 42 && flow.sharingSingleWindow && !flow.pickerOpen)

        // Host rebuilds capture for window 42 (even at same pixel dimensions as display)
        // → wait for the picked window's first real frame before opening the window.
        #expect(flow.receivedGeometryChanged(canvasOpen: false) == .presentPickedWindow)
        // Once open, geometry changes update in place (no new present action).
        #expect(flow.receivedGeometryChanged(canvasOpen: true) == nil)
    }

    @Test func connectToLockedHostNoticeAfterConfigureThenUnlockToPicker() {
        var flow = SingleWindowFlow()
        flow.beginSession(singleWindow: true)

        // Host omitted WireCaps.windowList while locked; configurePoll fires before
        // HOST_NOTICE(screenLocked) arrives 1 RTT later.
        let configured = flow.sessionConfigured(hostSupportsWindowList: false)
        #expect(configured == [.presentFullDisplay(closeExistingCanvas: false), .updateBanner(nil)])
        #expect(flow.userChoseSingleWindow)
        #expect(!flow.sharingSingleWindow)
        #expect(!flow.awaitingUnlockForPicker)

        // 1 RTT later HOST_NOTICE(screenLocked) arrives while Lock Screen canvas is open.
        let locked = flow.receivedHostNotice(HostNotice.screenLocked, canvasOpen: true)
        #expect(locked == [.updateBanner(.unlockToChooseWindow)])
        #expect(flow.awaitingUnlockForPicker)
        #expect(flow.banner == .unlockToChooseWindow)

        // User unlocks Mac → HOST_NOTICE(none) immediately closes the temporary Lock Screen
        // canvas and requests WINDOW_SELECT(0) for the picker.
        let unlocked = flow.receivedHostNotice(HostNotice.none, canvasOpen: true)
        #expect(unlocked == [.updateBanner(nil), .requestWindowList(closeTemporaryCanvas: true)])
        #expect(!flow.awaitingUnlockForPicker)
        #expect(flow.windowListRequested)
        #expect(flow.sharingSingleWindow)

        let opened = flow.receivedWindowList()
        #expect(opened)
        flow.pickedWindow(7)
        #expect(flow.receivedGeometryChanged(canvasOpen: false) == .presentPickedWindow)
    }

    @Test func connectToLockedHostNoticeBeforeConfigure() {
        var flow = SingleWindowFlow()
        flow.beginSession(singleWindow: true)

        // Fast LAN: HOST_NOTICE(screenLocked) arrives before configurePoll runs.
        let locked = flow.receivedHostNotice(HostNotice.screenLocked, canvasOpen: false)
        #expect(locked == [.updateBanner(.unlockToChooseWindow)])
        #expect(flow.awaitingUnlockForPicker)

        let configured = flow.sessionConfigured(hostSupportsWindowList: false)
        #expect(configured == [.presentFullDisplay(closeExistingCanvas: false),
                               .updateBanner(.unlockToChooseWindow)])
    }

    @Test func physicalUnlockBeforeConfigureStillRequestsWindowList() {
        var flow = SingleWindowFlow()
        flow.beginSession(singleWindow: true)

        _ = flow.receivedHostNotice(HostNotice.screenLocked, canvasOpen: false)
        let unlocked = flow.receivedHostNotice(HostNotice.none, canvasOpen: false)
        #expect(unlocked == [.updateBanner(nil)])

        // Initial HELLO omitted windowList while locked, but unlock already arrived.
        let configured = flow.sessionConfigured(hostSupportsWindowList: false)
        #expect(configured == [.requestWindowList(closeTemporaryCanvas: false)])
        #expect(flow.windowListRequested)
    }

    @Test func lockWhileLoadingWindowListOrShowingPicker() {
        // Case 1: locks while waiting for WINDOW_LIST.
        var loading = SingleWindowFlow()
        loading.beginSession(singleWindow: true)
        _ = loading.sessionConfigured(hostSupportsWindowList: true)
        let a1 = loading.receivedHostNotice(HostNotice.screenLocked, canvasOpen: false)
        #expect(a1 == [.presentFullDisplay(closeExistingCanvas: false), .updateBanner(.unlockToChooseWindow)])
        #expect(!loading.windowListRequested && loading.awaitingUnlockForPicker)
        // Late empty WINDOW_LIST is ignored while locked.
        let lateList = loading.receivedWindowList()
        #expect(!lateList)

        // Case 2: locks while WindowPicker is open.
        var picking = SingleWindowFlow()
        picking.beginSession(singleWindow: true)
        _ = picking.sessionConfigured(hostSupportsWindowList: true)
        let opened = picking.receivedWindowList()
        #expect(opened)
        let a2 = picking.receivedHostNotice(HostNotice.screenLocked, canvasOpen: false)
        #expect(a2 == [.closeWindowPicker, .presentFullDisplay(closeExistingCanvas: false),
                       .updateBanner(.unlockToChooseWindow)])
        #expect(!picking.pickerOpen && picking.awaitingUnlockForPicker)
    }

    @Test func lockMidSessionWhileViewingPickedWindowThenUnlock() {
        var flow = SingleWindowFlow()
        flow.beginSession(singleWindow: true)
        _ = flow.sessionConfigured(hostSupportsWindowList: true)
        let opened = flow.receivedWindowList()
        #expect(opened)
        flow.pickedWindow(99)
        #expect(flow.receivedGeometryChanged(canvasOpen: false) == .presentPickedWindow)

        // Mac locks mid-session while single-window canvas is open:
        // tear down single-window canvas and present Lock Screen with top banner.
        let locked = flow.receivedHostNotice(HostNotice.screenLocked, canvasOpen: true)
        #expect(locked == [.presentFullDisplay(closeExistingCanvas: true), .updateBanner(.unlockToChooseWindow)])
        #expect(flow.selectedWindowID == 0)
        #expect(!flow.sharingSingleWindow)
        #expect(flow.awaitingUnlockForPicker)

        // Host rebuilds engine to full display and reinforces HOST_NOTICE(screenLocked)
        // after re-HELLO: duplicate notice is idempotent (does not close/reopen canvas).
        let duplicate = flow.receivedHostNotice(HostNotice.screenLocked, canvasOpen: true)
        #expect(duplicate == [.updateBanner(.unlockToChooseWindow)])

        // User unlocks → immediately close Lock Screen canvas and open WindowPicker.
        let unlocked = flow.receivedHostNotice(HostNotice.none, canvasOpen: true)
        #expect(unlocked == [.updateBanner(nil), .requestWindowList(closeTemporaryCanvas: true)])
    }

    @Test func lockRightAfterPickingWindowDoesNotHang() {
        var flow = SingleWindowFlow()
        flow.beginSession(singleWindow: true)
        _ = flow.sessionConfigured(hostSupportsWindowList: true)
        let opened = flow.receivedWindowList()
        #expect(opened)
        flow.pickedWindow(55)

        // Before Host processes WINDOW_SELECT(55), Mac locks and refuses it.
        let locked = flow.receivedHostNotice(HostNotice.screenLocked, canvasOpen: false)
        #expect(locked == [.presentFullDisplay(closeExistingCanvas: false), .updateBanner(.unlockToChooseWindow)])
        #expect(flow.selectedWindowID == 0 && flow.awaitingUnlockForPicker)
    }

    @Test func sessionOffScreenDuringLockPreservesUnlockToPicker() {
        var flow = SingleWindowFlow()
        flow.beginSession(singleWindow: true)
        _ = flow.sessionConfigured(hostSupportsWindowList: false)
        _ = flow.receivedHostNotice(HostNotice.screenLocked, canvasOpen: true)
        #expect(flow.awaitingUnlockForPicker)

        // Fast user switch away: centered off-screen notice replaces top banner,
        // without losing awaitingUnlockForPicker.
        let off = flow.receivedHostNotice(HostNotice.sessionOffScreen, canvasOpen: true)
        #expect(off == [.updateBanner(.sessionOffScreen)])
        #expect(flow.awaitingUnlockForPicker)

        // Switch back to this user's Lock Screen: top banner returns.
        let backLocked = flow.receivedHostNotice(HostNotice.screenLocked, canvasOpen: true)
        #expect(backLocked == [.updateBanner(.unlockToChooseWindow)])

        // Unlock: opens picker.
        let unlocked = flow.receivedHostNotice(HostNotice.none, canvasOpen: true)
        #expect(unlocked == [.updateBanner(nil), .requestWindowList(closeTemporaryCanvas: true)])
    }

    @Test func fullDisplayModeShowsNoLockOverlay() {
        var flow = SingleWindowFlow()
        flow.beginSession(singleWindow: false)
        let configured = flow.sessionConfigured(hostSupportsWindowList: false)
        #expect(configured == [.presentFullDisplay(closeExistingCanvas: false)])

        let off = flow.receivedHostNotice(HostNotice.sessionOffScreen, canvasOpen: true)
        #expect(off == [.updateBanner(.sessionOffScreen)])
        // Transitioning sessionOffScreen → screenLocked clears the centered overlay.
        let locked = flow.receivedHostNotice(HostNotice.screenLocked, canvasOpen: true)
        #expect(locked == [.updateBanner(nil)])
        #expect(flow.banner == nil)
        #expect(!flow.awaitingUnlockForPicker)
        let cleared = flow.receivedHostNotice(HostNotice.none, canvasOpen: true)
        #expect(cleared == [.updateBanner(nil)])
    }

    @Test func hostWithoutWindowListNeverTriggersPickerOnSessionOffScreenClear() {
        var flow = SingleWindowFlow()
        flow.beginSession(singleWindow: true)
        _ = flow.sessionConfigured(hostSupportsWindowList: false)
        #expect(!flow.awaitingUnlockForPicker)

        let off = flow.receivedHostNotice(HostNotice.sessionOffScreen, canvasOpen: true)
        #expect(off == [.updateBanner(.sessionOffScreen)])
        let cleared = flow.receivedHostNotice(HostNotice.none, canvasOpen: true)
        #expect(cleared == [.updateBanner(nil)])
    }

    @Test func unknownFutureNoticeCodesAreIgnored() {
        var flow = SingleWindowFlow()
        flow.beginSession(singleWindow: true)
        _ = flow.sessionConfigured(hostSupportsWindowList: true)
        let ignored = flow.receivedHostNotice(99, canvasOpen: false)
        #expect(ignored.isEmpty)
        #expect(flow.hostNotice == HostNotice.none)
        #expect(flow.windowListRequested)
    }
}
