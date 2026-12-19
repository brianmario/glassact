import Testing
import GlassActShare
import GlassActWire

/// The capture lifecycle (§4.1) over a scripted backend: starts, restarts,
/// the system stopping a stream, and recovery's pacing.
@MainActor @Suite struct ScreenCaptureTests {
    @Test func startRunsOneStream() async {
        let rig = await Rig().started()
        #expect(rig.events == ["started 200×100"])
        #expect(rig.capture.isActive && rig.capture.isCapturing)
        #expect(rig.backend.running.map(\.filter) == ["display 1"])
        await rig.finish()
        #expect(rig.backend.running.isEmpty)
    }

    @Test func aStartThatFailsLeavesCaptureInactive() async {
        let rig = Rig()
        rig.backend.failStarts = 1
        _ = await rig.started()
        #expect(rig.events.count == 1 && rig.events[0].hasPrefix("startFailed"))
        #expect(!rig.capture.isActive && !rig.capture.isCapturing)
        // A second start is allowed.
        _ = await rig.started()
        #expect(rig.events.last == "started 200×100")
        await rig.finish()
    }

    /// Stopping while the first stream is still starting abandons it: it's
    /// stopped as soon as it comes up, and never reported.
    @Test func stopAbandonsAStartInFlight() async {
        let rig = Rig()
        rig.backend.holdStarts = true
        _ = await rig.started()
        rig.capture.stop()
        rig.backend.releaseStarts()
        await rig.settle()
        #expect(rig.events.isEmpty)
        #expect(rig.backend.running.isEmpty)
        #expect(rig.backend.log == ["start 0", "stop 0"])
    }

    // MARK: - The system stopping a stream

    @Test func aSystemStopRecoversAtTheSameSettings() async {
        let rig = Rig()
        var capturingTransitions: [Bool] = []
        rig.capture.onCapturingChanged = { capturingTransitions.append($0) }
        _ = await rig.started()
        #expect(capturingTransitions == [true])
        rig.backend.streams[0].systemStops(.system("display asleep"))
        await rig.settle()
        #expect(capturingTransitions == [true, false, true])
        #expect(rig.events == ["started 200×100", "recovered 1 display 1 1"])
        #expect(rig.sleeper.waits.isEmpty, "the first attempt doesn't wait")
        #expect(rig.backend.running.map(\.index) == [1])
        #expect(rig.backend.streams[1].settings == CaptureSettings(width: 200, height: 100))
        #expect(rig.capture.isCapturing)
        await rig.finish()
        #expect(capturingTransitions == [true, false, true, false])
    }

    @Test func theMenuBarStopIsReportedNotRecovered() async {
        let rig = await Rig().started()
        rig.backend.streams[0].systemStops(.userStopped)
        await rig.settle()
        #expect(rig.events == ["started 200×100", "stoppedFromMenuBar"])
        #expect(rig.backend.streams.count == 1)
        await rig.finish()
    }

    /// A stop report from a stream a restart already replaced is old news.
    @Test func aReplacedStreamsStopIsIgnored() async {
        let rig = await Rig().started()
        rig.capture.restart(filter: "display 1", width: 100, height: 50)
        await rig.settle()
        rig.backend.streams[0].systemStops(.system("late"))
        await rig.settle()
        #expect(rig.backend.streams.count == 2)
        #expect(rig.backend.running.map(\.index) == [1])
        await rig.finish()
    }

    // MARK: - Recovery's pacing

    /// No display at all: quick retries with growing waits, then the
    /// capture waits for a display to wake, polling once a minute.
    @Test func noDisplayRetriesThenWaitsForOne() async {
        let rig = await Rig().started()
        rig.backend.content = { _ in throw CaptureError.noDisplay }
        rig.backend.streams[0].systemStops(.system("display asleep"))
        await rig.settle()
        for _ in 1..<CaptureRecovery.quickAttempts {
            rig.sleeper.pass()
            await rig.settle()
        }
        #expect(rig.sleeper.waits == [1, 2, 3, 4, 5, 60])
        #expect(rig.capture.awaitingDisplay)
        #expect(rig.status.filter { $0.hasPrefix("capture paused") }.count == 1)
        // Failed attempts are logged on the first and every 12th, not each.
        #expect(rig.status.filter { $0.hasPrefix("capture recovery attempt") }
                == ["capture recovery attempt 1 failed: no display available — retrying"])

        // The screens wake: recovery tries at once, not at the next poll.
        rig.backend.content = { _ in CaptureContent(filter: "display 2", displayID: 2) }
        rig.capture.displayMayBeBack()
        await rig.settle()
        #expect(rig.events.last == "recovered 1 display 2 2")
        #expect(!rig.capture.awaitingDisplay && rig.capture.isCapturing)
        // The slow poll that was pending finds nothing to do.
        rig.sleeper.pass()
        await rig.settle()
        #expect(rig.backend.running.count == 1)
        await rig.finish()
    }

    /// Waking the display when nothing is waiting is not a reason to rebuild.
    @Test func displayMayBeBackIsIgnoredWhileCapturing() async {
        let rig = await Rig().started()
        rig.capture.displayMayBeBack()
        await rig.settle()
        #expect(rig.backend.streams.count == 1)
        await rig.finish()
    }

    @Test func aViewerConnectingRetriesAtOnce() async {
        let rig = await Rig().started()
        rig.backend.content = { _ in throw CaptureError.noDisplay }
        rig.backend.streams[0].systemStops(.system("display asleep"))
        await rig.settle()
        #expect(rig.sleeper.waits == [1])
        rig.backend.content = { _ in CaptureContent(filter: "display 1", displayID: 1) }
        rig.capture.retryNow()
        await rig.settle()
        #expect(rig.events.last == "recovered 1 display 1 1")
        await rig.finish()
    }

    @Test func aRevokedGrantStopsRecovery() async {
        let rig = await Rig().started()
        rig.backend.content = { _ in throw FakeBackend.Failure() }
        rig.backend.screenRecording = false
        rig.backend.streams[0].systemStops(.system("denied"))
        await rig.settle()
        #expect(rig.events.last == "revoked")
        #expect(!rig.sleeper.isWaiting)
        await rig.finish()
    }

    /// The shared window closed: recovery ends there instead of falling
    /// back to the whole display.
    @Test func aClosedWindowEndsRecovery() async {
        let rig = await Rig(target: .window(7)).started()
        rig.backend.content = { _ in throw CaptureError.windowClosed }
        rig.backend.streams[0].systemStops(.system("window gone"))
        await rig.settle()
        #expect(rig.events.last == "windowClosed")
        #expect(rig.backend.targets == [.window(7)])
        #expect(!rig.sleeper.isWaiting)
        #expect(rig.backend.streams.count == 1)
        await rig.finish()
    }

    /// Recovery asks what to capture on every attempt.
    @Test func recoveryFollowsTheTarget() async {
        let rig = await Rig().started()
        var target = CaptureTarget.display(1)
        rig.capture.target = { target }
        rig.backend.content = { t in
            guard case .display(2) = t else { throw CaptureError.noDisplay }
            return CaptureContent(filter: "display 2", displayID: 2)
        }
        rig.backend.streams[0].systemStops(.system("unplugged"))
        await rig.settle()
        target = .display(2)
        rig.sleeper.pass()
        await rig.settle()
        #expect(rig.backend.targets == [.display(1), .display(2)])
        #expect(rig.events.last == "recovered 2 display 2 2")
        await rig.finish()
    }

    // MARK: - Silent stalls

    @Test func twoStalledChecksInARowRecover() async {
        let rig = await Rig().started()
        rig.backend.streams[0].stalled = true
        rig.capture.checkHealth()
        await rig.settle()
        #expect(rig.backend.streams.count == 1, "one miss is not enough")
        rig.capture.checkHealth()
        await rig.settle()
        #expect(rig.backend.streams[0].stopped)
        #expect(rig.events.last == "recovered 1 display 1 1")
        await rig.finish()
    }

    @Test func aHealthyCheckResetsTheMisses() async {
        let rig = await Rig().started()
        rig.backend.streams[0].stalled = true
        rig.capture.checkHealth()
        rig.backend.streams[0].stalled = false
        rig.capture.checkHealth()
        rig.backend.streams[0].stalled = true
        rig.capture.checkHealth()
        await rig.settle()
        #expect(rig.backend.streams.count == 1)
        await rig.finish()
    }

    // MARK: - Restarts

    @Test func systemAudioStartsOffAndFollowsOnlyTheAdoptedStream() async {
        let rig = await Rig().started()
        #expect(!rig.backend.streams[0].settings.capturesAudio)
        rig.capture.setSystemAudio(true)
        rig.capture.setSystemAudio(true)
        #expect(rig.backend.streams[0].applied.map(\.capturesAudio) == [true])
        rig.capture.restart(filter: "display 1", width: 200, height: 100)
        await rig.settle()
        #expect(!rig.backend.streams[1].settings.capturesAudio)
        #expect(rig.backend.streams[1].applied.last?.capturesAudio == true)
        rig.backend.streams[1].systemStops(.system("display asleep"))
        await rig.settle()
        #expect(!rig.backend.streams[2].settings.capturesAudio)
        #expect(rig.backend.streams[2].applied.last?.capturesAudio == true)
        rig.capture.setSystemAudio(false)
        rig.capture.restart(filter: "display 1", width: 100, height: 50)
        rig.capture.setSystemAudio(true)
        rig.capture.setSystemAudio(false)
        await rig.settle()
        #expect(!rig.backend.streams[3].settings.capturesAudio)
        #expect(rig.backend.streams[3].applied.allSatisfy { !$0.capturesAudio })
        await rig.finish()
    }

    @Test func highRefreshSurvivesPauseResizeAndRecovery() async {
        let rig = await Rig().started()
        rig.capture.setFrameRate(120)
        rig.capture.setFrameRate(120)
        rig.capture.setFrameRate(1)
        #expect(rig.backend.streams[0].applied.map(\.framesPerSecond) == [120, 1])
        rig.capture.restart(filter: "window 7", width: 100, height: 50, framesPerSecond: 1)
        rig.capture.setFrameRate(120) // resume before the replacement starts
        await rig.settle()
        #expect(rig.backend.streams[1].settings.framesPerSecond == 1)
        #expect(rig.backend.streams[1].applied.last?.framesPerSecond == 120)
        rig.backend.streams[1].systemStops(.system("display asleep"))
        await rig.settle()
        #expect(rig.backend.running.map { $0.settings.framesPerSecond } == [120])
        rig.capture.restart(filter: "display 1", width: 200, height: 100, framesPerSecond: 120)
        await rig.settle()
        #expect(rig.backend.running.map { $0.settings.framesPerSecond } == [120])
        await rig.finish()
    }

    /// The old stream stops before the new one starts; the pointer setting
    /// carries over and the frame rate goes back to 60.
    @Test func aRestartReplacesTheStream() async {
        let rig = await Rig().started()
        rig.capture.setShowsCursor(false)
        rig.capture.setFrameRate(1)
        await rig.settle()
        #expect(rig.backend.streams[0].applied.last == CaptureSettings(width: 200, height: 100,
                                                                      framesPerSecond: 1, showsCursor: false))
        rig.capture.restart(filter: "window 7", width: 100, height: 50)
        #expect(!rig.capture.isCapturing, "mid-restart")
        await rig.settle()
        #expect(rig.backend.log == ["start 0", "stop 0", "start 1"])
        #expect(rig.backend.streams[1].filter == "window 7")
        #expect(rig.backend.streams[1].settings == CaptureSettings(width: 100, height: 50, showsCursor: false))
        #expect(rig.capture.isCapturing)
        await rig.finish()
    }

    /// A pause and a resume in quick succession land in that order: the
    /// stream must not be left at 1 fps, or with the pointer drawn back in.
    @Test func settingsChangesApplyInOrder() async {
        let rig = await Rig().started()
        rig.capture.setFrameRate(1)
        rig.capture.setShowsCursor(false)
        rig.capture.setFrameRate(60)
        #expect(rig.backend.streams[0].applied.map(\.framesPerSecond) == [1, 1, 60])
        #expect(rig.backend.streams[0].applied.last
                == CaptureSettings(width: 200, height: 100, framesPerSecond: 60, showsCursor: false))
        await rig.finish()
    }

    /// Restarts on top of each other: only the last one's stream is left
    /// running.
    @Test func overlappingRestartsLeaveOneStream() async {
        let rig = await Rig().started()
        rig.backend.holdStarts = true
        rig.capture.restart(filter: "display 1", width: 100, height: 50)
        await rig.settle()
        rig.capture.restart(filter: "display 1", width: 120, height: 60)
        rig.capture.restart(filter: "display 1", width: 140, height: 70)
        await rig.settle()
        rig.backend.releaseStarts()
        await rig.settle()
        #expect(rig.backend.running.map(\.settings.width) == [140])
        #expect(rig.capture.isCapturing)
        await rig.finish()
    }

    /// A restarted stream that won't start is recovered at its new size,
    /// not the old one.
    @Test func aRestartThatFailsRecoversAtTheNewSize() async {
        let rig = await Rig().started()
        rig.backend.failStarts = 1
        rig.capture.restart(filter: "display 1", width: 100, height: 50)
        await rig.settle()
        #expect(rig.sleeper.waits == [1], "recovery continues at attempt 2")
        rig.sleeper.pass()
        await rig.settle()
        #expect(rig.events.last == "recovered 2 display 1 1")
        #expect(rig.backend.running.map(\.settings) == [CaptureSettings(width: 100, height: 50)])
        await rig.finish()
    }

    @Test func restartingAStoppedCaptureDoesNothing() async {
        let rig = await Rig().started()
        rig.capture.stop()
        #expect(!rig.capture.restart(filter: "display 1", width: 100, height: 50))
        await rig.settle()
        #expect(rig.backend.streams.count == 1)
        await rig.finish()
    }

    /// `setShowsCursor(false)` arriving mid-restart (while `stream == nil`, e.g.
    /// when a Viewer negotiates cursor metadata during an initial Client
    /// Resolution resize) must not be dropped: `adopt` applies it as soon as
    /// the new stream starts, and later restarts preserve it.
    @Test func setShowsCursorDuringRestartAppliesOnceAdopted() async {
        let rig = await Rig().started()
        rig.backend.holdStarts = true
        rig.capture.restart(filter: "display 1", width: 100, height: 50)
        await rig.settle()
        #expect(!rig.capture.isCapturing, "mid-restart")
        rig.capture.setShowsCursor(false)
        rig.backend.releaseStarts()
        await rig.settle()
        #expect(rig.capture.isCapturing)
        #expect(rig.backend.streams[1].applied.last
                == CaptureSettings(width: 100, height: 50, showsCursor: false))

        rig.backend.holdStarts = false
        rig.capture.restart(filter: "display 1", width: 120, height: 60)
        await rig.settle()
        #expect(rig.backend.streams[2].settings
                == CaptureSettings(width: 120, height: 60, showsCursor: false))
        await rig.finish()
    }

    /// `setShowsCursor(false)` arriving while the initial `start()` is still in
    /// flight is applied once the stream is adopted.
    @Test func setShowsCursorDuringInitialStartAppliesOnceAdopted() async {
        let rig = Rig()
        rig.backend.holdStarts = true
        rig.capture.start(filter: "display 1", settings: CaptureSettings(width: 200, height: 100))
        await rig.settle()
        #expect(!rig.capture.isCapturing)
        rig.capture.setShowsCursor(false)
        rig.backend.releaseStarts()
        await rig.settle()
        #expect(rig.capture.isCapturing)
        let s = rig.backend.streams[0]
        #expect((s.applied.last ?? s.settings).showsCursor == false)
        await rig.finish()
    }

    /// `setShowsCursor(false)` arriving while recovery is rebuilding a lost
    /// stream (`stream == nil`) carries into the recovered stream.
    @Test func setShowsCursorDuringRecoveryAppliesToRecoveredStream() async {
        let rig = await Rig().started()
        rig.backend.holdStarts = true
        rig.backend.streams[0].systemStops(.system("display sleep"))
        await rig.settle()
        #expect(!rig.capture.isCapturing)
        rig.capture.setShowsCursor(false)
        rig.backend.releaseStarts()
        await rig.settle()
        #expect(rig.capture.isCapturing)
        let recovered = rig.backend.streams[1]
        #expect((recovered.applied.last ?? recovered.settings).showsCursor == false)
        await rig.finish()
    }

    @Test func restartStepsDownColorModeOnStartFailureAndPreservesAcrossRecovery() async {
        let rig = await Rig().started()
        var fallbacks: [ColorMode] = []
        rig.capture.onColorModeFallback = { fallbacks.append($0) }

        // First two starts fail (p3HDR10, p3_10), third (p3_8) succeeds:
        // callback must fire once after adoption with the final working mode.
        rig.backend.failStarts = 2
        #expect(rig.capture.restart(filter: "display 1", width: 200, height: 100, colorMode: .p3HDR10))
        await rig.settle()
        #expect(fallbacks == [.p3_8])
        #expect(rig.capture.isCapturing)
        #expect(rig.backend.running.map { $0.settings.colorMode } == [.p3_8])

        // System stop preserves the adopted colorMode across recovery.
        rig.backend.running[0].systemStops(.system("display sleep"))
        await rig.settle()
        #expect(rig.backend.running.map { $0.settings.colorMode } == [.p3_8])

        // Stepping all the way down from p3HDR10 -> p3_10 -> p3_8 -> sRGB8.
        fallbacks.removeAll()
        rig.backend.failStarts = 3
        #expect(rig.capture.restart(filter: "display 1", width: 200, height: 100, colorMode: .p3HDR10))
        await rig.settle()
        #expect(fallbacks == [.sRGB8])
        #expect(rig.backend.running.map { $0.settings.colorMode } == [.sRGB8])
        await rig.finish()
    }

    /// Reproduces virtual-display disconnect teardown: an in-flight `restart`
    /// targeting a removed virtual display (waiting on `old.stop()`) must be
    /// abandoned by `suspend()` before it can call `start()` on the dead filter
    /// and log `capture restart failed: ... — recovering`, while keeping capture
    /// active and preserving cursor state for a subsequent native `restart` or `stop`.
    @Test func suspendAbandonsInFlightRestartOnRemovedDisplayWithoutEnteringRecovery() async {
        let rig = Rig()
        rig.capture.start(
            filter: "virtual display 25",
            settings: CaptureSettings(width: 3528, height: 2142, showsCursor: false, colorMode: .p3_8)
        )
        await rig.settle()
        #expect(rig.capture.isCapturing)

        // Hold stream 0's stop while an overlapping restart onto the doomed virtual
        // display is queued; if stream 1 ever reached `start()`, it would fail.
        rig.backend.holdStops = true
        rig.backend.failStarts = 1
        #expect(rig.capture.restart(filter: "virtual display 25", width: 3528, height: 2142, colorMode: .sRGB8))
        await rig.settle()

        // Virtual display is removed: suspend capture before `old.stop()` finishes.
        rig.capture.suspend()
        rig.backend.releaseStops()
        await rig.settle()

        #expect(rig.capture.isActive && !rig.capture.isCapturing)
        #expect(rig.backend.running.isEmpty)
        #expect(rig.backend.log == ["start 0", "stop 0"])
        #expect(rig.backend.streams[1].failsToStart && !rig.backend.streams[1].started,
                "abandoned restart never called start() on the removed display")
        #expect(!rig.status.contains { $0.contains("capture restart failed") })
        #expect(rig.sleeper.waits.isEmpty && !rig.sleeper.isWaiting)

        // A late system-stop callback from the torn-down stream is ignored.
        rig.backend.streams[0].systemStops(.system("virtual display removed"))
        await rig.settle()
        #expect(!rig.status.contains { $0.contains("capture stopped by the system") })
        #expect(!rig.sleeper.isWaiting)

        // Rebuilding on the physical display preserves `showsCursor == false`.
        rig.backend.failStarts = 0
        #expect(rig.capture.restart(filter: "display 1", width: 1920, height: 1080, colorMode: .sRGB8))
        await rig.settle()
        #expect(rig.capture.isCapturing)
        #expect(rig.backend.running.map(\.filter) == ["display 1"])
        #expect(rig.backend.running.first?.settings
                == CaptureSettings(width: 1920, height: 1080, showsCursor: false, colorMode: .sRGB8))
        await rig.finish()
    }

    @Test func recoveryPacing() {
        #expect((1...8).map(CaptureRecovery.delay) == [0, 1, 2, 3, 4, 5, 5, 5])
        #expect((1...25).filter(CaptureRecovery.logs) == [1, 12, 24])
    }
}
