import CoreGraphics
import Foundation
import GlassActSession
import GlassActTransport
import GlassActWire
import Testing

/// Remembered Viewer session window sizes per host and display mode (#194).
@Suite struct SessionWindowSizingTests {
    private let fpA = String(repeating: "a1", count: 32)
    private let fpB = String(repeating: "b2", count: 32)
    private let laptopVisible = CGSize(width: 1512, height: 944)
    private let laptopMax = CGSize(width: 1492, height: 896)
    private let studioMax = CGSize(width: 2540, height: 1380)

    // MARK: - Mode mapping

    @Test func modeMappingAndMinimums() {
        #expect(SessionWindowMode(geometryMode: GeometryMode.clientResolution) == .matchThisMac)
        #expect(SessionWindowMode(geometryMode: GeometryMode.scale) == .scale)
        #expect(SessionWindowMode(geometryMode: GeometryMode.native) == .native)
        #expect(SessionWindowMode(geometryMode: GeometryMode.virtualDisplay) == .virtualDisplay)
        #expect(SessionWindowMode(geometryMode: GeometryMode.none) == nil)
        #expect(SessionWindowMode(geometryMode: 99) == nil)

        #expect(SessionWindowMode.virtualDisplay.requestsWindowSizeAtHandshake)
        #expect(SessionWindowMode.scale.requestsWindowSizeAtHandshake)
        #expect(!SessionWindowMode.matchThisMac.requestsWindowSizeAtHandshake)
        #expect(!SessionWindowMode.native.requestsWindowSizeAtHandshake)

        #expect(SessionWindowMode.virtualDisplay.minimumContentSize == CGSize(width: 320, height: 200))
        #expect(SessionWindowMode.scale.minimumContentSize == CGSize(width: 160, height: 120))
    }

    // MARK: - Ledger keying, isolation, TOFU migration, LRU, forget

    @Test func isolatesByHostAndDisplayMode() {
        var sizes = SessionWindowSizes()
        let r1 = sizes.record(CGSize(width: 1280, height: 800), fingerprint: fpA, addressKey: "mac-a.local:4433", mode: .virtualDisplay)
        let r2 = sizes.record(CGSize(width: 1200, height: 675), fingerprint: fpA, addressKey: "mac-a.local:4433", mode: .scale)
        let r3 = sizes.record(CGSize(width: 1100, height: 700), fingerprint: fpA, addressKey: "mac-a.local:4433", mode: .matchThisMac)
        let r4 = sizes.record(CGSize(width: 900, height: 600), fingerprint: fpA, addressKey: "mac-a.local:4433", mode: .native)
        let r5 = sizes.record(CGSize(width: 1400, height: 850), fingerprint: fpB, addressKey: "mac-b.local:4433", mode: .virtualDisplay)
        #expect(r1 && r2 && r3 && r4 && r5)

        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .virtualDisplay) == CGSize(width: 1280, height: 800))
        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .scale) == CGSize(width: 1200, height: 675))
        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .matchThisMac) == CGSize(width: 1100, height: 700))
        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .native) == CGSize(width: 900, height: 600))
        #expect(sizes.size(fingerprint: fpB, addressKey: nil, mode: .virtualDisplay) == CGSize(width: 1400, height: 850))
        #expect(sizes.size(fingerprint: fpB, addressKey: nil, mode: .scale) == nil)
    }

    @Test func normalizesFingerprintFormatsAndKeyStrings() {
        var sizes = SessionWindowSizes()
        let keyString = QUICIdentity.keyString(fpA)
        let colonUpper = stride(from: 0, to: fpA.count, by: 2).map { i in
            let start = fpA.index(fpA.startIndex, offsetBy: i)
            let end = fpA.index(start, offsetBy: 2)
            return fpA[start..<end].uppercased()
        }.joined(separator: ":")

        sizes.record(CGSize(width: 1234, height: 789), fingerprint: keyString, addressKey: nil, mode: .virtualDisplay)
        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .virtualDisplay) == CGSize(width: 1234, height: 789))
        #expect(sizes.size(fingerprint: colonUpper, addressKey: nil, mode: .virtualDisplay) == CGSize(width: 1234, height: 789))
        #expect(sizes.entries.count == 1)
    }

    @Test func addressFallbackBeforeTofuAndMigrationToFingerprint() {
        var sizes = SessionWindowSizes()
        // Pre-TOFU: only address is known.
        sizes.record(CGSize(width: 1000, height: 650), fingerprint: nil, addressKey: "Mac.Local:4433", mode: .virtualDisplay)
        sizes.record(CGSize(width: 1100, height: 619), fingerprint: nil, addressKey: "mac.local:4433", mode: .scale)
        #expect(sizes.size(fingerprint: "", addressKey: "mac.local:4433", mode: .virtualDisplay) == CGSize(width: 1000, height: 650))

        // Fingerprint already has a newer .scale entry; TOFU migration keeps fp's .scale and promotes addr's .virtualDisplay.
        sizes.record(CGSize(width: 1300, height: 731), fingerprint: fpA, addressKey: nil, mode: .scale)
        let migrated = sizes.migrateAddressToFingerprint(addressKey: "MAC.LOCAL:4433", fingerprint: fpA)
        #expect(migrated)
        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .virtualDisplay) == CGSize(width: 1000, height: 650))
        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .scale) == CGSize(width: 1300, height: 731))
        #expect(sizes.entries.allSatisfy { !$0.hostKey.hasPrefix("addr:") })

        // Recording under fpA also clears any stale addr entry for that same mode.
        sizes.record(CGSize(width: 960, height: 600), fingerprint: nil, addressKey: "mac.local:4433", mode: .native)
        sizes.record(CGSize(width: 1020, height: 640), fingerprint: fpA, addressKey: "mac.local:4433", mode: .native)
        #expect(sizes.entries.filter { $0.mode == .native }.count == 1)
        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .native) == CGSize(width: 1020, height: 640))
    }

    @Test func lruEvictionAndPromote() {
        var sizes = SessionWindowSizes(maxEntries: 3)
        let fp1 = String(repeating: "01", count: 32)
        let fp2 = String(repeating: "02", count: 32)
        let fp3 = String(repeating: "03", count: 32)
        let fp4 = String(repeating: "04", count: 32)

        sizes.record(CGSize(width: 1000, height: 600), fingerprint: fp1, addressKey: nil, mode: .virtualDisplay)
        sizes.record(CGSize(width: 1000, height: 600), fingerprint: fp2, addressKey: nil, mode: .virtualDisplay)
        sizes.record(CGSize(width: 1000, height: 600), fingerprint: fp3, addressKey: nil, mode: .virtualDisplay)
        // Promote fp1 so fp2 becomes the oldest.
        let promoted1 = sizes.promote(fingerprint: fp1, addressKey: nil, mode: .virtualDisplay)
        let promoted2 = sizes.promote(fingerprint: fp1, addressKey: nil, mode: .virtualDisplay)
        #expect(promoted1)
        #expect(!promoted2)

        sizes.record(CGSize(width: 1000, height: 600), fingerprint: fp4, addressKey: nil, mode: .virtualDisplay)
        #expect(sizes.entries.count == 3)
        #expect(sizes.size(fingerprint: fp1, addressKey: nil, mode: .virtualDisplay) != nil)
        #expect(sizes.size(fingerprint: fp2, addressKey: nil, mode: .virtualDisplay) == nil)
        #expect(sizes.size(fingerprint: fp3, addressKey: nil, mode: .virtualDisplay) != nil)
        #expect(sizes.size(fingerprint: fp4, addressKey: nil, mode: .virtualDisplay) != nil)
    }

    @Test func forgetRemovesMatchingHostEntriesOnly() {
        var sizes = SessionWindowSizes()
        sizes.record(CGSize(width: 1200, height: 800), fingerprint: fpA, addressKey: nil, mode: .virtualDisplay)
        sizes.record(CGSize(width: 1100, height: 620), fingerprint: fpA, addressKey: nil, mode: .scale)
        sizes.record(CGSize(width: 1000, height: 700), fingerprint: nil, addressKey: "mac-a.local:4433", mode: .native)
        sizes.record(CGSize(width: 1400, height: 900), fingerprint: fpB, addressKey: nil, mode: .virtualDisplay)

        // Forgetting only address keeps fingerprint entries when another known-host alias exists.
        let forgotAddr = sizes.forget(fingerprint: nil, addressKey: "mac-a.local:4433")
        #expect(forgotAddr)
        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .virtualDisplay) == CGSize(width: 1200, height: 800))
        #expect(sizes.size(fingerprint: nil, addressKey: "mac-a.local:4433", mode: .native) == nil)

        // Forgetting fingerprint clears all remaining entries for fpA without touching fpB.
        let forgotFp = sizes.forget(fingerprint: fpA, addressKey: "mac-a.local:4433")
        #expect(forgotFp)
        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .virtualDisplay) == nil)
        #expect(sizes.size(fingerprint: fpA, addressKey: nil, mode: .scale) == nil)
        #expect(sizes.size(fingerprint: fpB, addressKey: nil, mode: .virtualDisplay) == CGSize(width: 1400, height: 900))
    }

    @Test func rejectsInvalidSizesAndHandlesCorruptPlists() {
        var sizes = SessionWindowSizes()
        let bad1 = sizes.record(CGSize(width: 319, height: 200), fingerprint: fpA, addressKey: nil, mode: .virtualDisplay)
        let bad2 = sizes.record(CGSize(width: 320, height: 199), fingerprint: fpA, addressKey: nil, mode: .virtualDisplay)
        let bad3 = sizes.record(CGSize(width: CGFloat.nan, height: 600), fingerprint: fpA, addressKey: nil, mode: .scale)
        let bad4 = sizes.record(CGSize(width: 800, height: CGFloat.infinity), fingerprint: fpA, addressKey: nil, mode: .scale)
        let bad5 = sizes.record(CGSize(width: 800, height: 600), fingerprint: "not-a-fp", addressKey: nil, mode: .scale)
        #expect(!bad1 && !bad2 && !bad3 && !bad4 && !bad5)
        #expect(sizes.entries.isEmpty)

        // Corrupt, duplicate, and unknown-mode items in plist are ignored safely.
        let plist: [[String: Any]] = [
            ["host": "fp:\(fpA)", "mode": "virtualDisplay", "width": 1200, "height": 800],
            ["host": "fp:\(fpA)", "mode": "virtualDisplay", "width": 900, "height": 600], // duplicate
            ["host": "fp:\(fpB)", "mode": "futureMode", "width": 1200, "height": 800],     // unknown mode
            ["host": "fp:\(fpB)", "mode": "virtualDisplay", "width": 100, "height": 100], // below min
            ["host": "", "mode": "scale", "width": 1000, "height": 600],                  // empty host
            ["host": "fp:\(fpB)", "mode": "scale", "width": 1100, "height": 619],
        ]
        let decoded = SessionWindowSizes(plist: plist)
        #expect(decoded.entries.count == 2)
        #expect(decoded.size(fingerprint: fpA, addressKey: nil, mode: .virtualDisplay) == CGSize(width: 1200, height: 800))
        #expect(decoded.size(fingerprint: fpB, addressKey: nil, mode: .scale) == CGSize(width: 1100, height: 619))
        #expect(SessionWindowSizes(plist: "not-an-array").entries.isEmpty)
    }

    @Test @MainActor func storePersistsThroughUserDefaults() {
        let suiteName = "app.glassact.tests.windowsizes.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let store1 = SessionWindowSizeStore(defaults: defaults, key: "windowSizes")
        store1.save(CGSize(width: 1280.4, height: 799.6), fingerprint: fpA, addressKey: "mac.local:4433", mode: .virtualDisplay)
        store1.save(CGSize(width: 1120, height: 630), fingerprint: fpA, addressKey: "mac.local:4433", mode: .scale)

        let store2 = SessionWindowSizeStore(defaults: defaults, key: "windowSizes")
        #expect(store2.size(fingerprint: fpA, addressKey: nil, mode: .virtualDisplay) == CGSize(width: 1280, height: 800))
        #expect(store2.size(fingerprint: fpA, addressKey: nil, mode: .scale) == CGSize(width: 1120, height: 630))

        store2.forget(fingerprint: fpA, addressKey: "mac.local:4433")
        #expect(defaults.object(forKey: "windowSizes") == nil)
        #expect(SessionWindowSizeStore(defaults: defaults, key: "windowSizes").entries.isEmpty)
    }

    // MARK: - Handshake & initial window sizing

    @Test func handshakeGeometryClampsAcrossDisplays() {
        // No remembered size → screenMax.
        #expect(SessionWindowSizing.handshakeContentSize(remembered: nil, mode: .virtualDisplay, screenMax: laptopMax)
                == laptopMax)

        // Remembered size from a 5K monitor clamped when reconnecting on a 14" laptop.
        let fiveKWindow = CGSize(width: 2000, height: 1200)
        #expect(SessionWindowSizing.handshakeContentSize(remembered: fiveKWindow, mode: .virtualDisplay, screenMax: studioMax)
                == fiveKWindow)
        #expect(SessionWindowSizing.handshakeContentSize(remembered: fiveKWindow, mode: .virtualDisplay, screenMax: laptopMax)
                == laptopMax)

        // Remembered size smaller than screenMax is sent verbatim.
        let compact = CGSize(width: 1100, height: 700)
        #expect(SessionWindowSizing.handshakeContentSize(remembered: compact, mode: .scale, screenMax: laptopMax)
                == compact)

        // Respects minimum content size, unless screen itself is smaller.
        #expect(SessionWindowSizing.handshakeContentSize(remembered: CGSize(width: 100, height: 80),
                                                         mode: .virtualDisplay, screenMax: laptopMax)
                == CGSize(width: 320, height: 200))
        #expect(SessionWindowSizing.handshakeContentSize(remembered: CGSize(width: 100, height: 80),
                                                         mode: .virtualDisplay, screenMax: CGSize(width: 280, height: 180))
                == CGSize(width: 280, height: 180))
    }

    @Test func initialContentSizeVirtualDisplayAndTofuNewAddress() {
        // Handshake already requested the remembered size → open 1:1 at host's natural size.
        let natural = CGSize(width: 1200, height: 750)
        #expect(SessionWindowSizing.initialContentSize(
            natural: natural, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .virtualDisplay, virtualMode: true, panMode: false,
            remembered: CGSize(width: 1201, height: 751), handshakeAppliedRemembered: true
        ) == natural)

        // First TOFU connect on a new IP for a known host: handshake used laptopMax, then
        // observed fingerprint matched a saved 1100×700 size → open at 1100×700 (clamped).
        #expect(SessionWindowSizing.initialContentSize(
            natural: laptopMax, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .virtualDisplay, virtualMode: true, panMode: false,
            remembered: CGSize(width: 1100, height: 700), handshakeAppliedRemembered: false
        ) == CGSize(width: 1100, height: 700))

        // Same case moved from 5K display → clamped to laptopMax.
        #expect(SessionWindowSizing.initialContentSize(
            natural: laptopMax, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .virtualDisplay, virtualMode: true, panMode: false,
            remembered: CGSize(width: 2000, height: 1200), handshakeAppliedRemembered: false
        ) == laptopMax)
    }

    @Test func initialContentSizeAspectLockedModesHaveNoRoundingDriftAndRefitOnAspectChange() {
        // 14" MBP aspect (1512×982): 1000×649 must stay 1000×649 across repeated reconnects (no 1-pt shrink).
        let mbpNatural = CGSize(width: 1512, height: 982)
        var remembered = CGSize(width: 1000, height: 649)
        for _ in 0..<5 {
            remembered = SessionWindowSizing.initialContentSize(
                natural: mbpNatural, visibleFrameSize: laptopVisible, screenMax: laptopMax,
                mode: .matchThisMac, virtualMode: false, panMode: false,
                remembered: remembered, handshakeAppliedRemembered: false
            )
        }
        #expect(remembered == CGSize(width: 1000, height: 649))

        // 16:9 (2560×1440): 1001×563 stays 1001×563.
        let widescreen = CGSize(width: 2560, height: 1440)
        #expect(SessionWindowSizing.initialContentSize(
            natural: widescreen, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .scale, virtualMode: false, panMode: false,
            remembered: CGSize(width: 1001, height: 563), handshakeAppliedRemembered: true
        ) == CGSize(width: 1001, height: 563))

        // Moved from 5K (2000×1125) to 14" laptop (1492×896): width-clamped cleanly at 16:9.
        #expect(SessionWindowSizing.initialContentSize(
            natural: widescreen, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .matchThisMac, virtualMode: false, panMode: false,
            remembered: CGSize(width: 2000, height: 1125), handshakeAppliedRemembered: false
        ) == CGSize(width: 1492, height: 839))

        // Moved to wide, short screen (1600×700): height-clamped cleanly at 16:9.
        #expect(SessionWindowSizing.initialContentSize(
            natural: widescreen, visibleFrameSize: CGSize(width: 1620, height: 748),
            screenMax: CGSize(width: 1600, height: 700),
            mode: .matchThisMac, virtualMode: false, panMode: false,
            remembered: CGSize(width: 2000, height: 1125), handshakeAppliedRemembered: false
        ) == CGSize(width: 1244, height: 700))

        // Host display aspect changed (16:9 remembered 1200×675 → portrait 9:16 display): fits inside bound cleanly.
        let portrait = CGSize(width: 1080, height: 1920)
        let refitted = SessionWindowSizing.initialContentSize(
            natural: portrait, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .scale, virtualMode: false, panMode: false,
            remembered: CGSize(width: 1200, height: 675), handshakeAppliedRemembered: true
        )
        #expect(refitted == CGSize(width: 379, height: 674))

        // Scale Down upscaled past a small host display preserves the user's chosen window size.
        let smallHost = CGSize(width: 800, height: 450)
        #expect(SessionWindowSizing.initialContentSize(
            natural: smallHost, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .scale, virtualMode: false, panMode: false,
            remembered: CGSize(width: 1200, height: 675), handshakeAppliedRemembered: true
        ) == CGSize(width: 1200, height: 675))
    }

    @Test func initialContentSizeNativePanAndNonPan() {
        let fiveKNatural = CGSize(width: 2560, height: 1440)
        // Native pan mode default (no remembered size): 90% of visibleFrame.
        #expect(SessionWindowSizing.initialContentSize(
            natural: fiveKNatural, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .native, virtualMode: false, panMode: true,
            remembered: nil, handshakeAppliedRemembered: false
        ) == CGSize(width: floor(laptopVisible.width * 0.9), height: floor(laptopVisible.height * 0.9)))

        // Native pan mode remembered: free aspect, clamped to min(screenMax, natural).
        #expect(SessionWindowSizing.initialContentSize(
            natural: fiveKNatural, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .native, virtualMode: false, panMode: true,
            remembered: CGSize(width: 900, height: 700), handshakeAppliedRemembered: false
        ) == CGSize(width: 900, height: 700))

        // Native pan mode respects contentMaxSize = natural even on a wider local screen.
        let tallHost = CGSize(width: 1080, height: 1920)
        #expect(SessionWindowSizing.initialContentSize(
            natural: tallHost, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .native, virtualMode: false, panMode: true,
            remembered: CGSize(width: 1400, height: 850), handshakeAppliedRemembered: false
        ) == CGSize(width: 1080, height: 850))

        // Native non-pan (host fits on screen): aspect-locked to natural.
        let smallHost = CGSize(width: 1280, height: 800)
        #expect(SessionWindowSizing.initialContentSize(
            natural: smallHost, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: .native, virtualMode: false, panMode: false,
            remembered: CGSize(width: 1000, height: 625), handshakeAppliedRemembered: false
        ) == CGSize(width: 1000, height: 625))
    }

    @Test func singleWindowAndTemporaryLockScreenIgnoreRememberedSize() {
        let natural = CGSize(width: 1200, height: 800)
        // Passing mode: nil (as ViewerApp does for sharedWindow and temporaryLockDisplay) ignores remembered sizes.
        #expect(SessionWindowSizing.initialContentSize(
            natural: natural, visibleFrameSize: laptopVisible, screenMax: laptopMax,
            mode: nil, virtualMode: false, panMode: false,
            remembered: CGSize(width: 640, height: 480), handshakeAppliedRemembered: false
        ) == natural)
    }
}
