import CoreGraphics
import Foundation
import GlassActSession
import GlassActTransport
import GlassActWire
import ImageIO
import Testing
import UniformTypeIdentifiers

struct ViewerDuoUITests {
    // MARK: - HostUnlockCredentials

    @Test func unlockCredentialAccountKeyNormalization() {
        let hex = String(repeating: "ab", count: 32)
        let upper = hex.uppercased()
        let colon = stride(from: 0, to: 64, by: 2).map { i -> String in
            let start = hex.index(hex.startIndex, offsetBy: i)
            return String(hex[start..<hex.index(start, offsetBy: 2)])
        }.joined(separator: ":")
        let bech32 = QUICIdentity.keyString(hex)

        #expect(HostUnlockCredentials.accountKey(forFingerprint: hex) == hex)
        #expect(HostUnlockCredentials.accountKey(forFingerprint: upper) == hex)
        #expect(HostUnlockCredentials.accountKey(forFingerprint: colon) == hex)
        #expect(HostUnlockCredentials.accountKey(forFingerprint: bech32) == hex)

        // Never accept hostnames, empty strings, or malformed fingerprints.
        #expect(HostUnlockCredentials.accountKey(forFingerprint: nil) == nil)
        #expect(HostUnlockCredentials.accountKey(forFingerprint: "") == nil)
        #expect(HostUnlockCredentials.accountKey(forFingerprint: "studio.local") == nil)
        #expect(HostUnlockCredentials.accountKey(forFingerprint: String(repeating: "a", count: 63)) == nil)
        #expect(HostUnlockCredentials.accountKey(forFingerprint: String(repeating: "z", count: 64)) == nil)
    }

    @Test func unlockPasswordValidationMatchesHostRules() {
        #expect(HostUnlockCredentials.secretBytes(fromPassword: "") == .failure(.empty))

        let exactMax = String(repeating: "a", count: UnlockState.maxPasswordBytes)
        switch HostUnlockCredentials.secretBytes(fromPassword: exactMax) {
        case let .success(secret):
            #expect(secret.count == UnlockState.maxPasswordBytes)
            secret.wipe()
            #expect(secret.isWiped)
        case let .failure(err):
            Issue.record("expected 256-byte password to succeed, got \(err)")
        }

        let tooLong = String(repeating: "a", count: UnlockState.maxPasswordBytes + 1)
        #expect(HostUnlockCredentials.secretBytes(fromPassword: tooLong) == .failure(.tooLong))

        // Multi-byte UTF-8 counts in bytes, not scalar count.
        let multibyteTooLong = String(repeating: "é", count: 129) // 258 UTF-8 bytes
        #expect(HostUnlockCredentials.secretBytes(fromPassword: multibyteTooLong) == .failure(.tooLong))
        let multibyteExact = String(repeating: "é", count: 128) // 256 UTF-8 bytes
        if case let .success(secret) = HostUnlockCredentials.secretBytes(fromPassword: multibyteExact) {
            #expect(secret.count == 256)
            secret.wipe()
        } else {
            Issue.record("expected 256-byte UTF-8 password to succeed")
        }

        // C0 controls (including \r, \n, \t, \0, 0x1F) and DEL (0x7F) are rejected.
        for bad in ["pass\nword", "pass\rword", "pass\tword", "pass\0word", "pass\u{1F}word", "pass\u{7F}word"] {
            #expect(HostUnlockCredentials.secretBytes(fromPassword: bad) == .failure(.controlCharacters))
        }
    }

    @Test func unlockCredentialsUnavailableWithoutEntitlement() {
        // Test runner binaries have no provisioning profile / keychain access group.
        guard !HostUnlockCredentials.isAvailable else { return }
        let fp = String(repeating: "cd", count: 32)
        #expect(!HostUnlockCredentials.hasSavedPassword(forFingerprint: fp))
        let secret = SecretBytes(copying: Array("secret".utf8))
        defer { secret.wipe() }
        let saveResult = HostUnlockCredentials.savePassword(secret, forFingerprint: fp)
        if case .failure(.unavailable) = saveResult {
            // expected
        } else {
            Issue.record("expected .failure(.unavailable), got \(saveResult)")
        }
    }

    // MARK: - RemoteUnlockState

    @Test func remoteUnlockStateTransitions() {
        var state = RemoteUnlockState()
        #expect(!state.canShowUnlockBanner)

        // Screen locked before UNLOCK_STATE.available: banner stays hidden (older host or View Only).
        let locked1 = state.receivedHostNotice(HostNotice.screenLocked)
        #expect(!locked1)
        #expect(!state.canShowUnlockBanner)

        // Host advertises available: banner appears.
        let avail = state.receivedUnlockState(UnlockState.available)
        #expect(avail == .available)
        #expect(state.canShowUnlockBanner)

        // Sending unlock password → typed → unlocked.
        state.beginSend()
        #expect(state.isSending)
        let typed = state.receivedUnlockState(UnlockState.typed)
        #expect(typed == .typed)
        #expect(!state.isSending)
        #expect(state.feedback?.isError == false)

        // Screen unlocks: returns true so caller commits pending Keychain save.
        let unlocked = state.receivedHostNotice(HostNotice.none)
        #expect(unlocked)
        #expect(!state.isHostScreenLocked)
        #expect(!state.canShowUnlockBanner)
        #expect(state.feedback == nil)

        // Re-lock later in the same session: availability persists.
        let locked2 = state.receivedHostNotice(HostNotice.screenLocked)
        #expect(!locked2)
        #expect(state.canShowUnlockBanner)

        // Failed unlock attempt surfaces error.
        state.beginSend()
        let failed = state.receivedUnlockState(UnlockState.failed)
        #expect(failed == .failed)
        #expect(!state.isSending)
        #expect(state.feedback?.isError == true)

        // sessionOffScreen clears lock banner without reporting an unlock transition.
        let offScreen = state.receivedHostNotice(HostNotice.sessionOffScreen)
        #expect(!offScreen)
        #expect(!state.canShowUnlockBanner)

        // Timeout recovers stuck send.
        state.receivedHostNotice(HostNotice.screenLocked)
        state.beginSend()
        state.sendTimedOut()
        #expect(!state.isSending)
        #expect(state.feedback?.isError == true)

        // notLocked clears lock state.
        let notLocked = state.receivedUnlockState(UnlockState.notLocked)
        #expect(notLocked == .notLocked)
        #expect(!state.isHostScreenLocked)

        // Session end resets everything including availability.
        state.sessionEnded()
        #expect(!state.isHostUnlockAvailable)
        #expect(!state.isHostScreenLocked)
    }

    // MARK: - TextFocusMapper

    @Test func textFocusPrefersCaretBottomOverTallField() {
        let display = CGRect(x: 0, y: 0, width: 1440, height: 900)
        let focus = WireTextFocus(
            hasText: true,
            fieldX: 100, fieldY: 100, fieldW: 1200, fieldH: 700,
            caretX: 300, caretY: 250, caretW: 2, caretH: 20
        )
        let mapped = TextFocusMapper.map(focus, displayBounds: display)
        #expect(mapped != nil)
        // Caret bottom = 270 / 900 = 0.30 (not field bottom 800 / 900 = 0.89).
        #expect(abs((mapped?.targetBottomFraction ?? 0) - 0.30) < 0.001)
    }

    @Test func textFocusMapsNegativeOriginSecondaryDisplay() {
        let display = CGRect(x: -1920, y: -200, width: 1920, height: 1080)
        let focus = WireTextFocus(
            hasText: true,
            fieldX: -1400, fieldY: 300, fieldW: 400, fieldH: 40,
            caretX: -1380, caretY: 310, caretW: 2, caretH: 20
        )
        let mapped = TextFocusMapper.map(focus, displayBounds: display)
        #expect(mapped != nil)
        // Caret bottom in display = (330 - (-200)) / 1080 = 530 / 1080
        let expected = CGFloat(530.0 / 1080.0)
        #expect(abs((mapped?.targetBottomFraction ?? 0) - expected) < 0.001)
        #expect(abs((mapped?.fieldNormalized?.minX ?? 0) - CGFloat(520.0 / 1920.0)) < 0.001)
    }

    @Test func textFocusFieldFallbacksWithoutCaret() {
        let display = CGRect(x: 0, y: 0, width: 1000, height: 1000)

        // Short field (<= 100 pt): uses field bottom.
        let shortField = WireTextFocus(hasText: true, fieldX: 200, fieldY: 600, fieldW: 500, fieldH: 36)
        let mappedShort = TextFocusMapper.map(shortField, displayBounds: display)
        #expect(abs((mappedShort?.targetBottomFraction ?? 0) - 0.636) < 0.001)

        // Tall field (> 100 pt) with pointer inside: uses pointer Y so it doesn't yank to window bottom.
        let tallField = WireTextFocus(hasText: true, fieldX: 100, fieldY: 100, fieldW: 800, fieldH: 700)
        let mappedWithPtr = TextFocusMapper.map(tallField, displayBounds: display, pointerNormalizedY: 0.35)
        #expect(abs((mappedWithPtr?.targetBottomFraction ?? 0) - 0.35) < 0.001)

        // Tall field without pointer inside: uses upper visible band (minY + 60/1000).
        let mappedNoPtr = TextFocusMapper.map(tallField, displayBounds: display, pointerNormalizedY: 0.02)
        #expect(abs((mappedNoPtr?.targetBottomFraction ?? 0) - 0.16) < 0.001)

        // Off-display focus or hasText=false returns nil.
        let offDisplay = WireTextFocus(hasText: true, fieldX: 2500, fieldY: 100, fieldW: 200, fieldH: 30)
        #expect(TextFocusMapper.map(offDisplay, displayBounds: display) == nil)
        #expect(TextFocusMapper.map(.none, displayBounds: display) == nil)
    }

    // MARK: - TextFocusKeyboardPolicy

    @Test func textFocusKeyboardPolicyRespectsTouchAndHardwareKeyboard() {
        var policy = TextFocusKeyboardPolicy(touchWindow: 1.5)

        // Background focus without prior touch never summons keyboard.
        let a1 = policy.receivedTextFocus(hasText: true, at: 10.0, keyboardVisible: false, hasHardwareKeyboard: false)
        #expect(a1 == .none)

        // Touch followed by text focus with hardware keyboard attached: never summons.
        _ = policy.receivedTextFocus(hasText: false, at: 11.0, keyboardVisible: false, hasHardwareKeyboard: true)
        let a2 = policy.noteDirectTouch(at: 12.0, keyboardVisible: false, hasHardwareKeyboard: true)
        #expect(a2 == .none)
        let a3 = policy.receivedTextFocus(hasText: true, at: 12.1, keyboardVisible: false, hasHardwareKeyboard: true)
        #expect(a3 == .none)

        // Touch followed by text focus without hardware keyboard: auto-shows.
        _ = policy.receivedTextFocus(hasText: false, at: 13.0, keyboardVisible: false, hasHardwareKeyboard: false)
        let a4 = policy.noteDirectTouch(at: 14.0, keyboardVisible: false, hasHardwareKeyboard: false)
        #expect(a4 == .none)
        let a5 = policy.receivedTextFocus(hasText: true, at: 14.2, keyboardVisible: false, hasHardwareKeyboard: false)
        #expect(a5 == .showKeyboard)
        #expect(policy.autoShown)

        // Touch outside text field → hasText false → hides auto-shown keyboard.
        let a6 = policy.noteDirectTouch(at: 20.0, keyboardVisible: true, hasHardwareKeyboard: false)
        #expect(a6 == .none)
        let a7 = policy.receivedTextFocus(hasText: false, at: 20.1, keyboardVisible: true, hasHardwareKeyboard: false)
        #expect(a7 == .hideKeyboard)
        #expect(!policy.autoShown)

        // Manually opened keyboard is NEVER auto-hidden on hasText false.
        policy.noteDirectTouch(at: 25.0, keyboardVisible: false, hasHardwareKeyboard: false)
        let a8 = policy.receivedTextFocus(hasText: true, at: 25.1, keyboardVisible: false, hasHardwareKeyboard: false)
        #expect(a8 == .showKeyboard)
        policy.keyboardOpenedManually()
        policy.noteDirectTouch(at: 26.0, keyboardVisible: true, hasHardwareKeyboard: false)
        let a9 = policy.receivedTextFocus(hasText: false, at: 26.1, keyboardVisible: true, hasHardwareKeyboard: false)
        #expect(a9 == .none)

        // User explicitly dismissed keyboard: stays hidden on text focus updates until next tap,
        // and re-tapping an already-focused text field brings it back.
        policy.noteDirectTouch(at: 30.0, keyboardVisible: false, hasHardwareKeyboard: false)
        let a10 = policy.receivedTextFocus(hasText: true, at: 30.1, keyboardVisible: false, hasHardwareKeyboard: false)
        #expect(a10 == .showKeyboard)
        policy.keyboardDismissedByUser()
        let a11 = policy.receivedTextFocus(hasText: true, at: 30.5, keyboardVisible: false, hasHardwareKeyboard: false)
        #expect(a11 == .none)
        let a12 = policy.noteDirectTouch(at: 35.0, keyboardVisible: false, hasHardwareKeyboard: false)
        #expect(a12 == .showKeyboard)
    }

    // MARK: - DisplayOverviewLayout, DisplaySnapshotImage, DisplaySnapshotCache

    @Test func displayOverviewSpatialLayout() {
        var picker = DisplayPicker()
        _ = picker.geometryRequested(mode: GeometryMode.scale, singleWindow: false)
        picker.sessionStarted(hostLists: true)
        picker.received([
            WireDisplay(displayID: 1, name: "Studio Display", x: 0, y: 0, width: 2560, height: 1440, isMain: true, isShown: true),
            WireDisplay(displayID: 2, name: "Studio Display", x: -1920, y: 360, width: 1920, height: 1080, isMain: false, isShown: false),
        ])
        #expect(picker.shownDisplay?.displayID == 1)

        let layout = DisplayOverviewLayout.layout(for: picker)
        // Union: x in [-1920, 2560] (width 4480), y in [0, 1440] (height 1440)
        #expect(abs(layout.aspectRatio - CGFloat(4480.0 / 1440.0)) < 0.001)
        #expect(layout.tiles.count == 2)

        let left = layout.tiles.first { $0.id == 2 }
        let right = layout.tiles.first { $0.id == 1 }
        #expect(left?.name == "Studio Display 1")
        #expect(right?.name == "Studio Display 2")
        #expect(right?.isShown == true)
        #expect(abs((left?.normalizedFrame.minX ?? -1) - 0.0) < 0.001)
        #expect(abs((left?.normalizedFrame.minY ?? -1) - CGFloat(360.0 / 1440.0)) < 0.001)
        #expect(abs((right?.normalizedFrame.minX ?? -1) - CGFloat(1920.0 / 4480.0)) < 0.001)
        #expect(abs((right?.normalizedFrame.maxX ?? -1) - 1.0) < 0.001)
    }

    @Test func displaySnapshotImagePinsExpectedFormatAndBounds() throws {
        // Generate a tiny valid 8x6 JPEG image using CoreGraphics/ImageIO.
        let ctx = try #require(CGContext(
            data: nil, width: 8, height: 6, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        ))
        ctx.setFillColor(CGColor(red: 0.2, green: 0.7, blue: 0.4, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: 8, height: 6))
        let cg = try #require(ctx.makeImage())
        let data = NSMutableData()
        let dest = try #require(CGImageDestinationCreateWithData(data as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cg, nil)
        #expect(CGImageDestinationFinalize(dest))
        let jpegBytes = Array(data as Data)

        // Matching format decodes cleanly.
        let decoded = DisplaySnapshotImage.decodeCGImage(bytes: jpegBytes, format: WindowThumbFormat.jpeg)
        #expect(decoded?.width == 8)
        #expect(decoded?.height == 6)

        // Format mismatch MUST be rejected (strict type pinning).
        #expect(DisplaySnapshotImage.decodeCGImage(bytes: jpegBytes, format: WindowThumbFormat.webpLossy) == nil)
        #expect(DisplaySnapshotImage.decodeCGImage(bytes: jpegBytes, format: WindowThumbFormat.avif) == nil)
        #expect(DisplaySnapshotImage.decodeCGImage(bytes: jpegBytes, format: WindowThumbFormat.none) == nil)

        // Dimension cap enforced.
        #expect(DisplaySnapshotImage.decodeCGImage(bytes: jpegBytes, format: WindowThumbFormat.jpeg, maxDimension: 4) == nil)

        // Non-image / garbage bytes rejected.
        #expect(DisplaySnapshotImage.decodeCGImage(bytes: Array("%PDF-1.7\n".utf8), format: WindowThumbFormat.jpeg) == nil)
    }

    @Test func displaySnapshotCacheLifecycle() {
        var cache = DisplaySnapshotCache()
        let d1 = WireDisplay(displayID: 1, name: "Main", x: 0, y: 0, width: 1920, height: 1080,
                             isMain: true, isShown: true,
                             thumbFormat: WindowThumbFormat.webpLossy, thumbWidth: 160, thumbHeight: 90,
                             thumb: [1, 2, 3])
        let d2 = WireDisplay(displayID: 2, name: "Side", x: 1920, y: 0, width: 1920, height: 1080, isMain: false, isShown: false)

        cache.sync(with: [d1, d2])
        #expect(cache.entries[1]?.isFreshSnapshot == false)
        #expect(cache.entries[1]?.bytes == [1, 2, 3])
        #expect(cache.entries[2] == nil)

        cache.beginRefresh(for: [1, 2])
        #expect(cache.isRefreshing)

        cache.record(WireDisplaySnapshot(displayID: 1, format: WindowThumbFormat.webpLossy, width: 640, height: 360, bytes: [9, 8]))
        #expect(cache.isRefreshing)
        #expect(cache.entries[1]?.isFreshSnapshot == true)
        #expect(cache.entries[1]?.bytes == [9, 8])

        cache.record(WireDisplaySnapshot(displayID: 2, format: WindowThumbFormat.jpeg, width: 640, height: 360, bytes: [7, 6]))
        #expect(!cache.isRefreshing)
        #expect(cache.entries[2]?.bytes == [7, 6])

        // Removing display 2 prunes its snapshot.
        cache.sync(with: [d1])
        #expect(cache.entries[2] == nil)
        #expect(cache.entries[1]?.bytes == [9, 8])

        cache.clear()
        #expect(cache.entries.isEmpty)
        #expect(!cache.isRefreshing)
    }
}
