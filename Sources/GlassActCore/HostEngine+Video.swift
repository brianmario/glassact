import Foundation
import GlassActCodec
import GlassActTransport
import GlassActWire

/// Video (§4.6): pinned full-screen region formation (single region or 2-region
/// spatial tandem HEVC + Hybrid AV1 at high refresh on large displays), encoder
/// service, per-tile handoff, quality pressure and dissolve.
/// HostEngine extension: encodeQueue-confined like the engine itself.
extension HostEngine {
    // MARK: - Video regions

    /// Post-dissolve perceptual JND threshold (`TileLedger.perceptualJNDScore`, §4.6) exposed to `glassact-bench`.
    package static let perceptualJNDScore: UInt16 = TileLedger.perceptualJNDScore

    /// Proven thin-link threshold (`6 Mbit/s` = `750,000 B/s`, matching
    /// `GSCRegionEncoder.chroma420CapBps`) and maximum estimated in-stream `q = 1`
    /// (`TX_IDTX`) wire budget (`15 s`) before yielding quiescence on an oversized
    /// unscaled grid (e.g. 5K `14,400` `SB32`s on a `2 Mbit/s` tether) to GPU-scored
    /// two-tier JND `VP8L` tile repaint (§4.6).
    static let gscPersistentSettleThinLinkCapBytesPerSec = 750_000
    static let gscPersistentSettleMaxThinLinkSeconds = 15

    var keepsPersistentGSC4WithinThinLinkSettleBudget: Bool {
        var provenBytesPerSec = Int.max
        if case let .capped(bytes) = rateLimit, bytes > 0 {
            provenBytesPerSec = min(provenBytesPerSec, bytes)
        }
        let linkCap = linkCapacityBytesPerSecond
        if linkCap > 0 {
            provenBytesPerSec = min(provenBytesPerSec, linkCap)
        }
        if videoRate.rate > 0, (videoRate.linkMeasurements > 0 || videoRate.backoffs > 0) {
            provenBytesPerSec = min(provenBytesPerSec, videoRate.rate)
        }
        guard provenBytesPerSec < Self.gscPersistentSettleThinLinkCapBytesPerSec else {
            return true
        }
        let r = regionSlots[0].pixelRect
        guard r.w > 0, r.h > 0 else { return true }
        let totalSB32 = ((r.w + 31) / 32) * ((r.h + 31) / 32)
        let perSB = max(768, min(2048, regionSlots[0].estimatedLosslessBytesPerSB32))
        let estSettleBytes = Int64(totalSB32) * Int64(perSB)
        let budgetBytes = Int64(max(1, provenBytesPerSec)) * Int64(Self.gscPersistentSettleMaxThinLinkSeconds)
        return estSettleBytes <= budgetBytes
    }

    /// True when the active single-region 8-bit SDR `GSC4` stream stays pinned across
    /// quiescence and settles to bit-exact `q = 1` lossless in-stream instead of dissolving
    /// into `VP8L` tile datagrams (§4.6).
    var keepsPersistentGSC4AcrossQuiescence: Bool {
        guard persistentGSC4Enabled,
              regionActiveCount == 1,
              regionSlots[0].active,
              regionSlots[0].codec == VideoCodec.gsc4,
              regionSlots[0].encoder?.supportsInStreamLosslessSettle == true,
              !colorMode.is10Bit,
              !isUltraThinVideoRegime,
              videoRecoveryRung == 0,
              !gsc4UnavailableForCurrentGrid,
              !videoStalled,
              regionSlots[0].emptyDeliveries == 0,
              keepsPersistentGSC4WithinThinLinkSettleBudget else {
            return false
        }
        return true
    }

    /// True once an active persistent `GSC4` region has delivered its final `q = 1`
    /// (`sb_non_exact == 0`) lossless settle frame with zero pending or unsubmitted changes
    /// and zero owed/pending-lossy tiles left outside the region (`INV-8`).
    public var hasSettledPersistentVideoRegion: Bool {
        guard keepsPersistentGSC4AcrossQuiescence,
              regionSlots[0].startSent,
              regionSlots[0].changesKnown,
              regionSlots[0].overlayExact,
              regionSlots[0].framesPending == 0,
              !regionSlots[0].unsubmittedChanges,
              !regionSlots[0].syncRequestPending,
              regionSlots[0].encoder?.needsLosslessSettle == false,
              !ledger.hasOwed,
              pendingLossyTiles == 0 else {
            return false
        }
        return true
    }

    /// Current link/policy snapshot for `CrispMotionGate`.
    func crispLinkSnapshot(nowUS: UInt64) -> CrispMotionGate.LinkSnapshot {
        let cap: Int?
        if case let .capped(bytes) = rateLimit { cap = bytes } else { cap = nil }
        return CrispMotionGate.LinkSnapshot(
            srttUS: srttUS,
            queueDelayUS: governor.queueDelayUS,
            governorRate: governor.rate(rateLimit),
            rateCap: cap,
            linkCapacityBytesPerSecond: linkEstimate.recentCapacityBytesPerSecond(nowUS: nowUS),
            inSlowStart: governor.slowStart,
            inLossHold: governor.isInLossHold(nowUS: nowUS),
            encodeBound: governor.isEncodeBound,
            preferSharpness: policyPreferSharpness,
            preferSmoothness: policyPreferSmoothness
        )
    }

    /// True when the video path is operating in the ultra-thin `< 350 kbps` regime
    /// (`~200 kbps` Wi-Fi / shaper, or active Rung 1 compact recovery). Never engages
    /// from transient rate/link dips on `< 10 ms` `minRTT` LAN paths unless Rung 1
    /// compact recovery is active or bandwidth was explicitly capped `<= 350 kbps`.
    var isUltraThinVideoRegime: Bool {
        if videoRecoveryRung == 1 { return true }
        if case let .capped(bytes) = rateLimit, bytes * 8 <= Self.ultraThinVideoCapBps { return true }
        if isLowRTTLANPath { return false }
        if let cap = videoRate.bitrateCap, cap <= Self.ultraThinVideoCapBps { return true }
        let lcap = linkCapacityBytesPerSecond
        if lcap > 0, lcap * 8 <= Self.ultraThinVideoCapBps { return true }
        return false
    }

    /// Adjusts `videoRate.minRateBytesPerSecond` (`80 kbps` when Glass Act's `GSC4` or
    /// Hybrid AV1 is active or next to form on an unmeasured or `<= 500 kbps` link;
    /// `300 kbps` once `LinkEstimate` proves `> 500 kbps` on `GSC4`, or for HEVC / libaom AV1).
    func updateVideoRateFloor() {
        let provenAboveUltraThin = videoRecoveryRung == 0 && linkCapacityBytesPerSecond > 62_500
        let runningLowFloorCodec: Bool
        if regionActive {
            runningLowFloorCodec = (0..<regionActiveCount).allSatisfy { slot in
                let c = regionSlots[slot].codec
                if c == VideoCodec.gsc4 { return !provenAboveUltraThin }
                return videoAV1FromGlassAct && c == VideoCodec.av1
            }
        } else {
            let next = allowedVideoCodecs.first
            if next == VideoCodec.gsc4 {
                runningLowFloorCodec = !provenAboveUltraThin
            } else {
                runningLowFloorCodec = videoAV1FromGlassAct && next == VideoCodec.av1
            }
        }
        videoRate.minRateBytesPerSecond = runningLowFloorCodec
            ? VideoRateController.hybridMinRate
            : VideoRateController.minRate
    }

    /// Updates both `videoRate.minRateBytesPerSecond` and `videoRate.maxRateBytesPerSecond`
    /// (`40 Mbps` for 2-region spatial tandem, single-region 4:4:4 `GSC4`, or high-resolution
    /// `>= 2.0 MP` 10-bit/HDR streams, or HEVC in for `GSC4` by content; `20 Mbps` for other 8-bit
    /// single-region 4:2:0).
    func updateVideoRateBounds() {
        updateVideoRateFloor()
        if regionActiveCount >= 2 {
            videoRate.maxRateBytesPerSecond = 2 * VideoRateController.maxRate
        } else if regionActiveCount == 1,
                  regionSlots[0].codec == VideoCodec.gsc4 || contentCodec.onHEVC
                    || (colorMode.is10Bit && regionPixelRect.w * regionPixelRect.h >= 2_000_000) {
            videoRate.maxRateBytesPerSecond = VideoRateController.gsc4MaxRate
        } else if !regionActive,
                  colorMode.is10Bit,
                  (grid.width & ~1) * (grid.height & ~1) >= 2_000_000 {
            videoRate.maxRateBytesPerSecond = VideoRateController.gsc4MaxRate
        } else {
            videoRate.maxRateBytesPerSecond = VideoRateController.maxRate
        }
    }

    /// True when this Host runs on a base `Apple7` GPU (`7/8`-core M1) at or above `4.50 MP`
    /// (`>= baseApple7HEVCPreferredPixels`) or after `GSC4` refused/stepped down on this grid
    /// (`gsc4UnavailableForCurrentGrid`), with hardware `HEVC` negotiated outside the ultra-thin regime.
    var prefersHardwareHEVCForBaseApple7: Bool {
        guard hostIsBaseApple7GPU,
              ((grid.width & ~1) * (grid.height & ~1) >= Self.baseApple7HEVCPreferredPixels
                || gsc4UnavailableForCurrentGrid),
              negotiatedVideoCodecs.contains(VideoCodec.hevc),
              !isUltraThinVideoRegime,
              videoRecoveryRung == 0 else {
            return false
        }
        if gsc4UnavailableForCurrentGrid {
            return true
        }
        let linkCap = linkCapacityBytesPerSecond
        if linkCap > 0 && linkCap < 187_500 { return false }
        if videoRate.rate > 0 && videoRate.rate < 187_500 { return false }
        return true
    }

    func updateRung2Suppression(nowUS: UInt64) {
        guard videoSuppressedUntilUS != 0 else { return }
        let provenRoom = linkCapacityBytesPerSecond >= 31_250 // >= 250 kbps lifts fallback early
        if nowUS >= videoSuppressedUntilUS || provenRoom {
            videoSuppressedUntilUS = 0
            if videoRecoveryRung == 2 { videoRecoveryRung = 0 }
        }
    }

    func unsubmittedMaxAgeUS() -> UInt64 {
        isUltraThinVideoRegime ? Self.ultraThinFrameIntervalUS &* 2 : Self.videoUnsubmittedMaxAgeUS
    }

    func hasFreshUnsubmittedChanges(slotIndex s: Int, nowUS: UInt64) -> Bool {
        guard s < regionActiveCount, regionSlots[s].unsubmittedChanges else { return false }
        if !regionSlots[s].startSent {
            return Self.elapsedUS(nowUS, since: regionFormedAtUS) < Self.videoStartGraceUS
        }
        return Self.elapsedUS(nowUS, since: regionSlots[s].unsubmittedSinceUS) < unsubmittedMaxAgeUS()
    }

    func pruneStaleUnsubmittedChanges(slotIndex s: Int, nowUS: UInt64) {
        guard !keepsPersistentGSC4AcrossQuiescence else { return }
        if regionSlots[s].unsubmittedChanges && !hasFreshUnsubmittedChanges(slotIndex: s, nowUS: nowUS) {
            regionSlots[s].unsubmittedChanges = false
            regionSlots[s].unsubmittedSinceUS = 0
        }
    }

    func canDissolveForQuiescence(nowUS: UInt64) -> Bool {
        guard regionActive, !contentPaused else { return false }
        if keepsPersistentGSC4AcrossQuiescence { return false }
        if videoRecoveryRung == 1 || (isUltraThinVideoRegime && !regionInitialSyncDrained) {
            let encodingPending = (0..<regionActiveCount).contains { regionSlots[$0].framesPending > 0 }
            if encodingPending || transport.videoInFlightBytes > 0 {
                return false
            }
        }
        let awaitingStart = (0..<regionActiveCount).contains { !regionSlots[$0].startSent }
        if awaitingStart && Self.elapsedUS(nowUS, since: regionFormedAtUS) < Self.videoStartGraceUS {
            return false
        }
        let trailingWork = (0..<regionActiveCount).contains { s in
            let activePending = regionSlots[s].framesPending > 0
                && Self.elapsedUS(nowUS, since: regionSlots[s].pendingSinceUS) < Self.videoTrailingDrainGraceUS
            return activePending || hasFreshUnsubmittedChanges(slotIndex: s, nowUS: nowUS)
        }
        if trailingWork { return false }
        return true
    }

    func effectiveRegionQuietTicksLimit(nowUS: UInt64) -> Int {
        if isUltraThinVideoRegime {
            let scale = max(1, regionQuietLimit / Self.videoQuietTicksLimit)
            return Self.ultraThinVideoQuietTicks * scale
        }
        if regionFromColdStart && crispLANMotionGating && crispGate.isEligible(crispLinkSnapshot(nowUS: nowUS)) {
            return CrispMotionGate.coldStartQuietTicks
        }
        return regionQuietLimit
    }

    func effectiveRegionQuietUSLimit(nowUS: UInt64) -> UInt64 {
        if isUltraThinVideoRegime {
            let scale = UInt64(max(1, regionQuietLimit / Self.videoQuietTicksLimit))
            return Self.ultraThinVideoQuietUS &* scale
        }
        if regionFromColdStart && crispLANMotionGating && crispGate.isEligible(crispLinkSnapshot(nowUS: nowUS)) {
            return CrispMotionGate.coldStartQuietUS
        }
        return Self.videoQuietUSLimit &* UInt64(regionQuietLimit) / UInt64(Self.videoQuietTicksLimit)
    }

    /// With high refresh (or ultra-thin time-based dissolve), use the same deadline
    /// on a capture, an INV-4 drop or a timer tick. Otherwise keep the released tick shortcut.
    func regionQuietOnCapture(nowUS: UInt64) -> Bool {
        guard canDissolveForQuiescence(nowUS: nowUS) else { return false }
        if highRefreshNegotiated || isUltraThinVideoRegime {
            return Self.elapsedUS(nowUS, since: regionLastChangeUS) >= effectiveRegionQuietUSLimit(nowUS: nowUS)
        }
        return regionQuietTicks >= effectiveRegionQuietTicksLimit(nowUS: nowUS)
    }

    func canReformVideo(nowUS: UInt64) -> Bool {
        updateRung2Suppression(nowUS: nowUS)
        if videoSuppressedUntilUS != 0 && nowUS < videoSuppressedUntilUS { return false }
        guard highRefreshNegotiated else { return videoTickCounter - lastDissolveTick >= 3 }
        guard let lastDissolveUS else { return true }
        return Self.elapsedUS(nowUS, since: lastDissolveUS) >= Self.videoReformDelayUS
    }

    func recentlyDissolvedMotion(nowUS: UInt64) -> Bool {
        guard highRefreshNegotiated else { return videoTickCounter - lastMotionDissolveTick <= Self.videoReformWindowTicks }
        guard let lastMotionDissolveUS else { return false }
        return Self.elapsedUS(nowUS, since: lastMotionDissolveUS) <= Self.videoReformWindowUS
    }

    /// Reduced video phase for INV-4-dropped ticks: no hashes exist, so there
    /// is no churn evidence and nothing forms — an active region keeps
    /// streaming (its frames don't ride batches) and can still dissolve.
    func videoSaturatedTick(frame: UnsafeRawBufferPointer, bytesPerRow: Int,
                            dirtyRects: [DirtyRect]?, nowUS: UInt64) {
        videoTickCounter += 1
        if !regionActive {
            // Count INV-4 drops during active lossless streaming, and also when
            // explicit fresh capture damage arrives during a post-dissolve repaint
            // drain (`drainPendingWhileStatic` / static `ReplayLoop` settle ticks
            // pass `dirtyRects: []` or `nil`).
            let hasFreshDamage = dirtyRects?.contains(where: { $0.width > 0 && $0.height > 0 }) == true
            if crispLANMotionGating && (ledger.pendingRepaintCount == 0 || hasFreshDamage) {
                crispGate.noteDroppedBatch(nowUS: nowUS)
            }
            return
        }
        serviceRegion(frame: frame, bytesPerRow: bytesPerRow, dirtyRects: dirtyRects, nowUS: nowUS)
        checkVideoDeliveryBudget(nowUS: nowUS)
        if regionActive && regionQuietOnCapture(nowUS: nowUS) {
            dissolveRegion(nowUS: nowUS)
        }
    }

    func recordCrispFormation(_ reason: CrispMotionGate.FormReason) {
        guard reason != .ineligibleLink else { return }
        stats.crispVideoFormations += 1
        switch reason {
        case .sustainedBytes: stats.crispFormBytes += 1
        case .sustainedTiles: stats.crispFormTiles += 1
        case .sustainedEncodeTime: stats.crispFormEncode += 1
        case .backpressure: stats.crispFormBackpressure += 1
        case .ineligibleLink: break
        }
    }

    /// True before Step 5 qualification when at least `pinnedFormMinTiles` fresh candidates
    /// both churned since `lastObservedHash` and will qualify for transmission (guaranteeing
    /// `demandCount >= pinnedFormMinTiles` and `churningCandidateCount` without running Step 5/6).
    func preStep5ChurnReady() -> Bool {
        var churning = 0
        for i in 0..<worklistFresh {
            let idx = Int(worklist[i])
            let h = hashResults[i]
            if h != lastObservedHash[idx]
                && h != ledger[idx].ackedHash
                && ledger.qualifies(idx, hash: h, allowLossy: false) {
                churning += 1
                if churning >= Self.pinnedFormMinTiles { return true }
            }
        }
        return false
    }

    /// Service + quiescence-dissolve phase for an active (or non-forming) tick once
    /// pre-pack formation checks have completed.
    func serviceActiveVideoAfterPack(
        frame: UnsafeRawBufferPointer,
        bytesPerRow: Int,
        dirtyRects: [DirtyRect]?,
        formedThisTick: Bool,
        nowUS: UInt64
    ) {
        if formedThisTick {
            // Keep pre-formation `lastObservedHash` behaviour for region-covered tiles
            // while recording any uncovered odd-edge tiles that remained in `worklist`.
            for i in 0..<worklist.count {
                let idx = Int(worklist[i])
                if !inRegion[idx] {
                    lastObservedHash[idx] = hashResults[i]
                }
            }
            return
        }
        noteObservedHashes()
        if regionActive {
            serviceRegion(frame: frame, bytesPerRow: bytesPerRow, dirtyRects: dirtyRects, nowUS: nowUS)
            checkVideoDeliveryBudget(nowUS: nowUS)
            if regionActive && regionQuietOnCapture(nowUS: nowUS) {
                dissolveRegion(nowUS: nowUS)
            }
        }
    }

    /// True when at least `threshold` of this tick's fresh candidates actually
    /// changed since their last observation (and differ from the ACKed
    /// copy). Owed repaint/carry tiles are excluded so a dissolve repaint
    /// never mistakes its own cold tiles for fresh churn. Must run before
    /// `noteObservedHashes` refreshes `lastObservedHash`.
    func churningCandidateCount(atLeast threshold: Int) -> Bool {
        var churning = 0
        for i in 0..<worklistFresh {
            let idx = Int(worklist[i])
            let h = hashResults[i]
            if h != lastObservedHash[idx] && h != ledger[idx].ackedHash {
                churning += 1
                if churning >= threshold { return true }
            }
        }
        return false
    }

    /// Records this tick's candidate hashes as the last observation of each
    /// position — the churn baseline for the next formation check.
    func noteObservedHashes() {
        for i in 0..<worklist.count {
            lastObservedHash[Int(worklist[i])] = hashResults[i]
        }
    }

    /// A cap, the video rate or a queued link reads below what two codecs' or HEVC's frames need
    /// (`tandemMinLinkBytesPerSecond`, 20 Mbit/s). False while nothing has been measured.
    func linkShown(under minimum: Int) -> Bool {
        if videoRate.rate > 0 && videoRate.rate < minimum { return true }
        if case let .capped(bytes) = rateLimit, bytes < minimum { return true }
        let linkCap = linkCapacityBytesPerSecond
        return linkCap > 0 && linkCap < minimum
    }

    /// Whether a full-screen region of `(w × h)` spanning tile rows `r0...r1`
    /// should split horizontally into 2 spatial tandem regions:
    /// slot 0 (top half, `floor(rows/2)` rows) on hardware VT HEVC +
    /// slot 1 (bottom half, `ceil(rows/2)` rows) on Glass Act Hybrid AV1 (§4.6).
    func canFormTandem(w: Int, h: Int, r0: Int, r1: Int) -> Bool {
        guard tandemEnabled, !hostIsBaseApple7GPU, multiRegionNegotiated, highRefreshNegotiated, videoAV1FromGlassAct else {
            return false
        }
        guard w * h >= tandemMinPixels, r1 - r0 + 1 >= 4 else { return false }
        // Yield while single-region 4:4:4 `VideoCodec.gsc4` leads `negotiatedVideoCodecs` and
        // remains eligible for this grid — including at `t = 0` before `linkRoom.hasRoom` — so
        // 2-region 4:2:0 tandem never blocks the `t = 1 s` `1 → 1` `GSC4` upgrade. If `GSC4`
        // refuses this grid's working set (or in 10-bit/HDR where `GSC4` is excluded), tandem
        // engages normally.
        if negotiatedVideoCodecs.first == VideoCodec.gsc4 && !gsc4UnavailableForCurrentGrid {
            return false
        }
        let allowed = allowedVideoCodecs
        guard allowed.first == VideoCodec.av1, allowed.contains(VideoCodec.hevc) else { return false }
        // On thin links, bandwidth (not single-encoder throughput) is the
        // bottleneck: keep single-region AV1 for full-frame prediction and one
        // keyframe instead of splitting across two codecs.
        if linkShown(under: Self.tandemMinLinkBytesPerSecond) { return false }
        // Before any bandwidth measurement proves >= 20 Mbit/s, allow immediate
        // cold-start tandem only on LAN-class RTT (<= 15 ms) or unmeasured local
        // rigs (srttUS == 0). High-RTT paths start on single-region AV1 (one
        // keyframe on thin links) and upgrade in place once throughput proves fast.
        return linkProvenOrNear
    }

    /// The link has carried 20 Mbit/s, or its RTT is a LAN's (or not measured).
    var linkProvenOrNear: Bool {
        videoRate.rate >= Self.tandemMinLinkBytesPerSecond
            || linkCapacityBytesPerSecond >= Self.tandemMinLinkBytesPerSecond
            || linkDeliveredBytesPerSecond >= Self.tandemMinLinkBytesPerSecond
            || srttUS <= Self.tandemColdStartMaxSrttUS
    }

    /// Startup bitrate floor (`6 Mbit/s`, matching `GSCRegionEncoder.chroma420CapBps`) for
    /// single-region `GSC4` on a confirmed clean low-RTT (`<= 15 ms`) path before
    /// `VideoRateController` measures a bottleneck, so LAN / local-Tailnet `GSC4` opens in full
    /// `4:4:4` from frame 0 without bursting key-boosted `12 Mbit/s` frames into unmeasured
    /// `15–25 Mbit/s` Wi-Fi buffers (ramping to `10+ Mbit/s` key boost and `40 Mbit/s` uncapped
    /// within ~1 s of clean windows), while `> 15 ms` WAN / tether paths keep `3 Mbit/s`.
    static let gsc4LowRTTStartupFloorBps = 6_000_000

    /// Per-slot bitrate cap from `videoRate.bitrateCap`, proportional to pixel area.
    func effectiveBitrateCap(for slotIndex: Int) -> Int? {
        guard var totalCap = videoRate.bitrateCap else { return nil }
        let refNowUS = max(lastEncodeNowUS, latestEngineNowUS)
        if regionActiveCount == 1,
           slotIndex == 0,
           regionSlots[0].codec == VideoCodec.gsc4,
           videoRate.rate == 0,
           srttUS > 0,
           srttUS <= Self.tandemColdStartMaxSrttUS,
           (videoNetworkQueueUS ?? 0) < VideoRateController.queueLowUS,
           !isVideoRecentlyLinkPressured(nowUS: refNowUS),
           linkCapacityBytesPerSecond == 0,
           videoRecoveryRung == 0 {
            var floorBps = Self.gsc4LowRTTStartupFloorBps
            if case let .capped(bytes) = rateLimit, bytes > 0 {
                let userCapBps = bytes >= Int.max / 8 ? Int.max : bytes * 8
                floorBps = min(floorBps, userCapBps)
            }
            totalCap = max(totalCap, floorBps)
        }
        guard regionActiveCount > 1 else { return totalCap }
        let totalArea = max(1, regionPixelRect.w * regionPixelRect.h)
        let r = regionSlots[slotIndex].pixelRect
        let share = Int(Int64(totalCap) * Int64(r.w * r.h) / Int64(totalArea))
        return max(300_000, share)
    }

    func applyBitrateCaps() {
        for s in 0..<regionActiveCount {
            let cap = effectiveBitrateCap(for: s)
            regionSlots[s].lastAppliedBitrateCap = cap
            regionSlots[s].hasAppliedBitrateCap = true
            regionSlots[s].encoder?.setBitrateCap(cap)
        }
    }

    func forEachActiveEncoder(_ body: (any VideoRegionEncoder) -> Void) {
        for s in 0..<regionActiveCount {
            if let encoder = regionSlots[s].encoder { body(encoder) }
        }
    }

    /// Forms the full-screen region (trimmed to even pixel dimensions —
    /// 4:2:0 needs them), either as 2 spatial tandem halves (top HEVC + bottom
    /// Hybrid AV1 on large high-refresh displays) or as 1 pinned full-screen
    /// region, and submits initial sync frame(s).
    func formRegion(frame: UnsafeRawBufferPointer, bytesPerRow: Int, nowUS: UInt64, coldStart: Bool = false) {
        guard let factory = videoEncoderFactory, !videoStalled else { return }
        updateRung2Suppression(nowUS: nowUS)
        guard videoSuppressedUntilUS == 0 || nowUS >= videoSuppressedUntilUS else { return }
        if gsc4UnavailableForCurrentGrid,
           (!hostIsBaseApple7GPU || (grid.width & ~1) * (grid.height & ~1) < Self.baseApple7HEVCPreferredPixels),
           gsc4StepDownAtUS != 0,
           Self.elapsedUS(nowUS, since: gsc4StepDownAtUS) >= Self.gsc4StepDownCooldownUS {
            gsc4UnavailableForCurrentGrid = false
            gsc4StepDownAtUS = 0
        }
        updateVideoRateFloor()
        let c0 = 0, r0 = 0
        var c1 = grid.cols - 1
        var r1 = grid.rows - 1
        let ts = TileGrid.tileSize
        let x = 0, y = 0
        // Drop edge tiles that would make pixel dims odd (4:2:0).
        if (min((c1 + 1) * ts, grid.width) - x) & 1 == 1 { c1 -= 1 }
        if (min((r1 + 1) * ts, grid.height) - y) & 1 == 1 { r1 -= 1 }
        let w = min((c1 + 1) * ts, grid.width) - x
        let h = min((r1 + 1) * ts, grid.height) - y
        guard c1 >= c0, r1 >= r0, w >= ts, h >= ts else { return }
        // Paging anti-thrash: re-forming shortly after a motion dissolve means
        // the quiet limit undershot the workload's gaps — escalate it so the
        // region survives them (each avoided dissolve saves a lossless
        // repaint); a re-form after a long calm (or a calm cold-start dissolve)
        // keeps the baseline limit.
        regionQuietLimit = !coldStart && recentlyDissolvedMotion(nowUS: nowUS)
            ? Self.videoQuietTicksMax : Self.videoQuietTicksLimit

        let sbCols = (w + 63) / 64
        let sbRows = (h + 63) / 64

        var formedTandem = false
        var singleStarted: (encoder: any VideoRegionEncoder, codec: UInt8, generation: UInt32)?
        var tandemStarted: (
            enc0: any VideoRegionEncoder, gen0: UInt32,
            enc1: any VideoRegionEncoder, gen1: UInt32,
            splitRow: Int, h0: Int, h1: Int
        )?

        let targetHz = highRefreshNegotiated ? 120 : 60
        func tryStartTandem() -> Bool {
            guard let av1Enc = factory(VideoCodec.av1),
                  let hevcEnc = factory(VideoCodec.hevc) else { return false }
            let splitRow = r0 + (r1 - r0 + 1) / 2
            let h0 = (splitRow - r0) * ts
            let h1 = h - h0
            guard h0 >= ts, h1 >= ts, h0 & 1 == 0, h1 & 1 == 0 else { return false }
            regionGeneration &+= 1
            let gen0 = regionGeneration
            regionGeneration &+= 1
            let gen1 = regionGeneration
            hevcEnc.setColorMode(colorMode)
            hevcEnc.setTargetFrameRate(targetHz)
            hevcEnc.setLatencyPriority(policyPreferSmoothness)
            av1Enc.setColorMode(colorMode)
            av1Enc.setTargetFrameRate(targetHz)
            av1Enc.setLatencyPriority(policyPreferSmoothness)
            let ok0 = hevcEnc.start(width: w, height: h0, onFrame: { [weak self] data, sync, config in
                self?.videoEncoderDelivered(slotIndex: 0, generation: gen0, data: data, sync: sync, config: config)
            })
            let ok1 = ok0 && av1Enc.start(width: w, height: h1, onFrame: { [weak self] data, sync, config in
                self?.videoEncoderDelivered(slotIndex: 1, generation: gen1, data: data, sync: sync, config: config)
            })
            if ok0 && ok1 {
                tandemStarted = (hevcEnc, gen0, av1Enc, gen1, splitRow, h0, h1)
                formedTandem = true
                return true
            }
            if ok0 { hevcEnc.stop() }
            return false
        }

        if canFormTandem(w: w, h: h, r0: r0, r1: r1) {
            _ = tryStartTandem()
        }

        if !formedTandem {
            // Try negotiated codecs in preference order; re-evaluate `allowedVideoCodecs`
            // dynamically if `GSC4` refuses this grid's working set so base-`Apple7`
            // falls straight to hardware `HEVC` (skipping `AV1` GPU compute) and faster
            // Macs unlock 2-region tandem before falling back.
            regionGeneration &+= 1
            let generation = regionGeneration
            var triedCodecs: UInt32 = 0
            while let codec = allowedVideoCodecs.first(where: { (triedCodecs & (1 << UInt32($0 & 31))) == 0 }) {
                triedCodecs |= (1 << UInt32(codec & 31))
                guard let encoder = factory(codec) else { continue }
                encoder.setColorMode(colorMode)
                encoder.setTargetFrameRate(targetHz)
                encoder.setLatencyPriority(policyPreferSmoothness)
                if encoder.start(width: w, height: h, onFrame: { [weak self] data, sync, config in
                    self?.videoEncoderDelivered(slotIndex: 0, generation: generation, data: data, sync: sync, config: config)
                }) {
                    singleStarted = (encoder, codec, generation)
                    break
                }
                if codec == VideoCodec.gsc4, !gsc4UnavailableForCurrentGrid {
                    gsc4UnavailableForCurrentGrid = true
                    gsc4StepDownAtUS = 0
                    if canFormTandem(w: w, h: h, r0: r0, r1: r1), tryStartTandem() {
                        break
                    }
                }
            }
            if !formedTandem {
                guard singleStarted != nil else { return }
            }
        }

        regionFromColdStart = coldStart
        regionColdStartHeavyStreak = 0
        regionInitialSyncDrained = false
        videoInitialSyncBytes = 0
        videoInitialSyncSentUS = 0
        videoRate.noteRegionBoundary()
        resetVideoFlightTracking()
        crispGate.reset()
        regionTileBox = (c0, r0, c1, r1)
        regionPixelRect = (x, y, w, h)
        regionQuietTicks = 0
        regionFormedAtUS = nowUS
        regionLastChangeUS = nowUS
        regionUpgradeFailed = false

        let neededBytes = w * h * 4
        if regionPixels == nil || regionPixelsCapacity < neededBytes {
            regionPixels?.deallocate()
            regionPixels = .allocate(byteCount: neededBytes, alignment: 16_384)
            regionPixelsCapacity = neededBytes
        }
        let neededChanged = sbCols * sbRows
        if regionChanged == nil || regionChangedCapacity < neededChanged {
            regionChanged?.deallocate()
            regionChanged = .allocate(capacity: neededChanged)
            regionChangedCapacity = neededChanged
        }
        regionChanged!.baseAddress!.initialize(repeating: 0, count: neededChanged)

        if let t = tandemStarted {
            regionActiveCount = 2
            regionSplitRow = t.splitRow
            regionSlots[0].active = true
            regionSlots[0].generation = t.gen0
            regionSlots[0].tileBox = (c0, r0, c1, t.splitRow - 1)
            regionSlots[0].pixelRect = (x, y, w, t.h0)
            regionSlots[0].pixelByteOffset = 0
            regionSlots[0].changedOffset = 0
            regionSlots[0].changedCount = (t.splitRow - r0) * sbCols
            regionSlots[0].shownGeneration = nil

            regionSlots[1].active = true
            regionSlots[1].generation = t.gen1
            regionSlots[1].tileBox = (c0, t.splitRow, c1, r1)
            regionSlots[1].pixelRect = (x, y + t.h0, w, t.h1)
            regionSlots[1].pixelByteOffset = t.h0 * w * 4
            regionSlots[1].changedOffset = (t.splitRow - r0) * sbCols
            regionSlots[1].changedCount = (sbRows - (t.splitRow - r0)) * sbCols
            regionSlots[1].shownGeneration = nil

            beginRegionStream(slotIndex: 0, encoder: t.enc0, codec: VideoCodec.hevc, nowUS: nowUS)
            beginRegionStream(slotIndex: 1, encoder: t.enc1, codec: VideoCodec.av1, nowUS: nowUS)
        } else if let s = singleStarted {
            if s.codec != negotiatedVideoCodecs.first, !videoAV1FromGlassAct, !linkRoom.hasRoom,
               negotiatedVideoCodecs.first.map(LinkRoomPolicy.governs) == true {
                stats.videoRegionsWithoutAV1 += 1
            }
            regionActiveCount = 1
            regionSplitRow = r1 + 1
            regionSlots[0].active = true
            regionSlots[0].generation = s.generation
            regionSlots[0].tileBox = (c0, r0, c1, r1)
            regionSlots[0].pixelRect = (x, y, w, h)
            regionSlots[0].pixelByteOffset = 0
            regionSlots[0].changedOffset = 0
            regionSlots[0].changedCount = neededChanged
            regionSlots[0].shownGeneration = nil

            regionSlots[1].active = false
            regionSlots[1].encoder = nil
            regionSlots[1].shownGeneration = nil

            beginRegionStream(slotIndex: 0, encoder: s.encoder, codec: s.codec, nowUS: nowUS)
        }
        updateVideoRateBounds()

        // Video never touches the viewer's canvas (it is an overlay), so the
        // ACKed belief stays true — late ACKs for pre-formation sends
        // describe the canvas correctly — and dissolve compares against it
        // to repaint only what changed.
        for row in r0...r1 {
            for col in c0...c1 {
                let idx = row * grid.cols + col
                inRegion[idx] = true
                ledger.clearOwed(idx)
            }
        }
        stats.videoRegionsFormed += 1
        onVideoCodecChanged?(activeVideoCodec)
        traceDrag("region form tick=\(videoTickCounter) slots=\(regionActiveCount) box=(\(c0),\(r0))-(\(c1),\(r1)) bytesOut=\(stats.bytesOut)")
        extractRegion(frame: frame, bytesPerRow: bytesPerRow, into: regionPixels!)
        regionPixelsCaptureUS = currentCaptureUS
        for s in 0..<regionActiveCount {
            regionSlots[s].refreshQuietSinceUS = 0
            regionSlots[s].lastPixelsCaptureUS = currentCaptureUS
        }
        submitInitialFrames()
    }

    /// A new stream for `regionSlots[slotIndex]`: `encoder`, already started under
    /// `regionSlots[slotIndex].generation`, with the policy's settings; its first
    /// frame, a sync frame, goes with a VIDEO_START and claims every tile of the slot.
    func beginRegionStream(slotIndex s: Int, encoder: any VideoRegionEncoder, codec: UInt8, nowUS: UInt64) {
        regionSlots[s].encoder = encoder
        regionSlots[s].changesKnown = false // (its first frame has no frame before it)
        regionSlots[s].codec = codec
        if effectiveQualityLevel > 0 { encoder.setQualityLevel(effectiveQualityLevel) } // carry policy+level across form
        let initialCap = effectiveBitrateCap(for: s)
        regionSlots[s].lastAppliedBitrateCap = initialCap
        regionSlots[s].hasAppliedBitrateCap = true
        encoder.setBitrateCap(initialCap)
        if let qp = regionMaxFrameQP { encoder.setMaxFrameQP(qp) }
        if smoothFloor { encoder.setSmoothMotion(true) }
        if policyPreferSharpness { encoder.setPreferSharpness(true) }
        encoder.setReducedFrames(reducedFramesNegotiated && codec == VideoCodec.av1)
        regionSlots[s].startSent = false
        regionSlots[s].frameSeq = 0
        regionSlots[s].framesPending = 0
        regionSlots[s].pendingSyncs = 0
        regionSlots[s].pendingSinceUS = 0
        regionSlots[s].submitHead = 0
        for i in 0..<Self.videoPendingFramesCap {
            regionSlots[s].submitIsLosslessSettle[i] = false
            regionSlots[s].submitChangedFraction[i] = 1.0
        }
        regionSlots[s].lastSubmitUS = 0
        regionSlots[s].lastLargeMotionUS = 0
        regionSlots[s].lastAnyChangeUS = max(nowUS, 1)
        regionSlots[s].lastLosslessSettleSubmitUS = 0
        regionSlots[s].lastRefineSubmitUS = 0
        regionSlots[s].lastLosslessSettleSB32Budget = 0
        regionSlots[s].estimatedLosslessBytesPerSB32 = 640
        regionSlots[s].overlayExact = false
        regionSlots[s].unsubmittedChanges = false
        regionSlots[s].unsubmittedSinceUS = 0
        if codec != regionSlots[s].lastFrameEstimateCodec {
            regionSlots[s].frameBytesEWMA = 0
            regionSlots[s].lastInterFrameBytes = 0
            regionSlots[s].frameChangedFracEWMA = 1.0
            regionSlots[s].syncBytesEWMA = 0
            regionSlots[s].lastFrameEstimateCodec = codec
        }
        regionSlots[s].emptyDeliveries = 0
        regionSlots[s].syncRequestPending = false // the new generation starts on a sync frame
        if regionSlots[s].lastPixelsCaptureUS == 0 {
            regionSlots[s].lastPixelsCaptureUS = regionPixelsCaptureUS
        }
        resetClaimsInFlight(slotIndex: s)
        let (c0, r0, c1, r1) = regionSlots[s].tileBox
        for row in r0...r1 {
            for col in c0...c1 {
                let idx = row * grid.cols + col
                regionTileChangedUS[idx] = nowUS // still only after the first frame has shown
                stillHash[idx] = 0
                recordHandoffUS[idx] = 0
                handoffBackoffUS[idx] = 0
                handoffDue[idx] = false
                videoShown[idx] = false
            }
        }
        for t in regionSlots[s].claimPendingTiles { claimPending[Int(t)] = false }
        regionSlots[s].claimPendingTiles.removeAll(keepingCapacity: true)
    }

    /// Moves a live single region up to tandem (when Hybrid AV1 shaders finish
    /// compiling on a large high-refresh display) or to the codec the link allows
    /// first (`allowedVideoCodecs`) when it ranks ahead of the region's.
    ///
    /// In place, without a STOP: new generation VIDEO_START(s) and sync frame(s)
    /// over the overlay, so the screen keeps showing video and nothing is repainted.
    /// Only upward; judged once a second.
    func upgradeRegionCodec(nowUS: UInt64) {
        guard upgradesLiveRegions, videoRecoveryRung == 0, regionActiveCount == 1, !regionUpgradeFailed,
              let factory = videoEncoderFactory else { return }
        let r = regionPixelRect
        let box = regionTileBox
        let ts = TileGrid.tileSize

        let targetHz = highRefreshNegotiated ? 120 : 60
        // Upgrade single HEVC region directly to 2-region tandem once Hybrid AV1 is ready.
        if canFormTandem(w: r.w, h: r.h, r0: box.r0, r1: box.r1) {
            guard let av1Enc = factory(VideoCodec.av1) else { return } // shaders still compiling
            guard let hevcEnc = factory(VideoCodec.hevc) else {
                regionUpgradeFailed = true
                return
            }
            let splitRow = box.r0 + (box.r1 - box.r0 + 1) / 2
            let h0 = (splitRow - box.r0) * ts
            let h1 = r.h - h0
            guard h0 >= ts, h1 >= ts, h0 & 1 == 0, h1 & 1 == 0 else { return }
            let gen0 = regionGeneration &+ 1
            let gen1 = gen0 &+ 1
            hevcEnc.setColorMode(colorMode)
            hevcEnc.setTargetFrameRate(targetHz)
            hevcEnc.setLatencyPriority(policyPreferSmoothness)
            av1Enc.setColorMode(colorMode)
            av1Enc.setTargetFrameRate(targetHz)
            av1Enc.setLatencyPriority(policyPreferSmoothness)
            let ok0 = hevcEnc.start(width: r.w, height: h0, onFrame: { [weak self] data, sync, config in
                self?.videoEncoderDelivered(slotIndex: 0, generation: gen0, data: data, sync: sync, config: config)
            })
            let ok1 = ok0 && av1Enc.start(width: r.w, height: h1, onFrame: { [weak self] data, sync, config in
                self?.videoEncoderDelivered(slotIndex: 1, generation: gen1, data: data, sync: sync, config: config)
            })
            guard ok0 && ok1 else {
                if ok0 { hevcEnc.stop() }
                regionUpgradeFailed = true
                return
            }
            let sbCols = (r.w + 63) / 64
            let sbRows = (r.h + 63) / 64
            regionSlots[0].encoder?.stop()
            if regionSlots[0].startSent { regionSlots[0].shownGeneration = regionSlots[0].generation }
            regionGeneration = gen1
            regionActiveCount = 2
            regionSplitRow = splitRow
            videoRate.maxRateBytesPerSecond = 2 * VideoRateController.maxRate

            regionSlots[0].active = true
            regionSlots[0].generation = gen0
            regionSlots[0].tileBox = (box.c0, box.r0, box.c1, splitRow - 1)
            regionSlots[0].pixelRect = (r.x, r.y, r.w, h0)
            regionSlots[0].pixelByteOffset = 0
            regionSlots[0].changedOffset = 0
            regionSlots[0].changedCount = (splitRow - box.r0) * sbCols

            regionSlots[1].active = true
            regionSlots[1].generation = gen1
            regionSlots[1].tileBox = (box.c0, splitRow, box.c1, box.r1)
            regionSlots[1].pixelRect = (r.x, r.y + h0, r.w, h1)
            regionSlots[1].pixelByteOffset = h0 * r.w * 4
            regionSlots[1].changedOffset = (splitRow - box.r0) * sbCols
            regionSlots[1].changedCount = (sbRows - (splitRow - box.r0)) * sbCols
            regionSlots[1].shownGeneration = nil
            regionSlots[1].lastPixelsCaptureUS = max(regionSlots[0].lastPixelsCaptureUS, regionPixelsCaptureUS)

            if let map = regionChanged {
                map.baseAddress!.initialize(repeating: 0, count: sbCols * sbRows)
            }
            beginRegionStream(slotIndex: 0, encoder: hevcEnc, codec: VideoCodec.hevc, nowUS: nowUS)
            beginRegionStream(slotIndex: 1, encoder: av1Enc, codec: VideoCodec.av1, nowUS: nowUS)
            updateVideoRateBounds()
            stats.videoCodecUpgrades += 1
            onVideoCodecChanged?(activeVideoCodec)
            traceDrag("region upgrade to tandem tick=\(videoTickCounter) bytesOut=\(stats.bytesOut)")
            submitInitialFrames()
            return
        }

        guard let best = allowedVideoCodecs.first, best != regionSlots[0].codec else { return }
        if (prefersHardwareHEVCForBaseApple7 || hostIsBaseApple7GPU) && regionSlots[0].codec == VideoCodec.hevc {
            return
        }
        guard let rank = negotiatedVideoCodecs.firstIndex(of: best),
              rank < negotiatedVideoCodecs.firstIndex(of: regionSlots[0].codec) ?? Int.max,
              let encoder = factory(best) else { return }
        let generation = regionGeneration &+ 1
        encoder.setColorMode(colorMode)
        encoder.setTargetFrameRate(targetHz)
        encoder.setLatencyPriority(policyPreferSmoothness)
        guard encoder.start(width: r.w, height: r.h, onFrame: { [weak self] data, sync, config in
            self?.videoEncoderDelivered(slotIndex: 0, generation: generation, data: data, sync: sync, config: config)
        }) else {
            if best == VideoCodec.gsc4, !gsc4UnavailableForCurrentGrid {
                gsc4UnavailableForCurrentGrid = true
                gsc4StepDownAtUS = 0
                upgradeRegionCodec(nowUS: nowUS)
                return
            }
            regionUpgradeFailed = true
            return
        }
        stats.videoCodecUpgrades += 1
        replaceRegionEncoder(encoder, codec: best, generation: generation, nowUS: nowUS)
        traceDrag("region codec upgrade tick=\(videoTickCounter) codec=\(best) bytesOut=\(stats.bytesOut)")
    }

    /// Puts a started encoder in place of the single region's: a new VIDEO_START and sync frame, no
    /// dissolve. The old stream's frames still in its encoder come back under the old generation and
    /// are dropped (`videoEncoderDelivered`); its frames in flight are older than the START.
    private func replaceRegionEncoder(_ encoder: any VideoRegionEncoder, codec: UInt8, generation: UInt32,
                                      nowUS: UInt64) {
        regionSlots[0].encoder?.stop()
        if regionSlots[0].startSent { regionSlots[0].shownGeneration = regionSlots[0].generation }
        regionGeneration = generation
        regionSlots[0].generation = generation
        beginRegionStream(slotIndex: 0, encoder: encoder, codec: codec, nowUS: nowUS)
        updateVideoRateBounds()
        onVideoCodecChanged?(codec)
        submitInitialFrames()
    }

    /// Prefer Smooth Motion (§4.6): moves a live region from `GSC4` to fast HEVC once `GSC4` stays
    /// behind the motion, and back once the screen is calm (`ContentCodecPolicy`).
    ///
    /// Only onto a link that hasn't shown itself slow: HEVC's extra frames cost bytes, and on a thin
    /// link a sync frame mid-motion costs more than the codec gains (BENCHMARKS "Switch a live region's
    /// codec in place"). The way back is always open: nothing moves then.
    func followContentCodec(nowUS: UInt64) {
        guard regionActive, regionActiveCount == 1, regionSlots[0].active, !contentPaused else { return }
        let codec = regionSlots[0].codec
        if contentCodec.onHEVC, codec != VideoCodec.hevc || !policyPreferSmoothness {
            // Something else moved the region, or `upgradeRegionCodec` now will.
            contentCodec.leave(nowUS: nowUS)
            updateVideoRateBounds()
            return
        }
        guard policyPreferSmoothness, upgradesLiveRegions, videoRecoveryRung == 0, !regionUpgradeFailed,
              !hostIsBaseApple7GPU, !gsc4UnavailableForCurrentGrid,
              negotiatedVideoCodecs.contains(VideoCodec.gsc4), negotiatedVideoCodecs.contains(VideoCodec.hevc)
        else { return }
        let next: UInt8
        if contentCodec.onHEVC {
            guard contentCodec.isCalm(nowUS: nowUS) else { return }
            next = VideoCodec.gsc4
        } else {
            guard codec == VideoCodec.gsc4,
                  contentCodec.wantsHEVC(frameUS: regionSlots[0].encoder?.recentFrameUS ?? 0, nowUS: nowUS),
                  linkRoom.hasRoom, !linkShown(under: ContentCodecPolicy.minLinkBytesPerSecond), linkProvenOrNear else { return }
            next = VideoCodec.hevc
        }
        guard let encoder = videoEncoderFactory?(next) else { return }
        let r = regionPixelRect
        let generation = regionGeneration &+ 1
        encoder.setColorMode(colorMode)
        encoder.setTargetFrameRate(highRefreshNegotiated ? 120 : 60)
        encoder.setLatencyPriority(policyPreferSmoothness)
        guard encoder.start(width: r.w, height: r.h, onFrame: { [weak self] data, sync, config in
            self?.videoEncoderDelivered(slotIndex: 0, generation: generation, data: data, sync: sync, config: config)
        }) else {
            regionUpgradeFailed = true // the stream it has goes on
            return
        }
        if next == VideoCodec.hevc { contentCodec.enter(nowUS: nowUS) } else { contentCodec.leave(nowUS: nowUS) }
        stats.videoContentSwaps += 1
        replaceRegionEncoder(encoder, codec: next, generation: generation, nowUS: nowUS)
        traceDrag("region codec by content tick=\(videoTickCounter) codec=\(next) bytesOut=\(stats.bytesOut)")
    }

    /// Whether a live region restarts its encoder for a frame-QP ceiling `change` looser (positive) or
    /// sharper (negative). Always for a looser one: the link can't carry the frames there are. A
    /// sharper one spends more bits a frame, so only where the link hasn't shown itself slow, and never
    /// under Prefer Smooth Motion, which would pay in frames for it (BENCHMARKS "A live HEVC region
    /// follows its frame-QP ceiling"). The region's next stream takes the ceiling either way.
    func restartsForCeiling(_ change: Int) -> Bool {
        if change >= 0 { return change > 0 }
        return !policyPreferSmoothness && !linkShown(under: Self.tandemMinLinkBytesPerSecond)
    }

    /// Restarts a live region's encoder when it can only follow a changed latency preference
    /// (`setLatencyPriority`) or frame-QP ceiling (`pendingMaxFrameQPChange`) from a new stream. The
    /// Viewer's preference arrives after the first region may have formed, the ceiling moves with the
    /// link, and full-screen video may never dissolve it.
    ///
    /// In place, as `upgradeRegionCodec`; judged once a second, so flipping a setting back and
    /// forth costs one sync frame a second at most.
    func followEncoderSettings(nowUS: UInt64) {
        guard regionActive, upgradesLiveRegions, videoRecoveryRung == 0, !regionUpgradeFailed,
              let factory = videoEncoderFactory else { return }
        for s in 0..<regionActiveCount {
            guard regionSlots[s].active, let running = regionSlots[s].encoder else { continue }
            let forLatency = running.setLatencyPriority(policyPreferSmoothness)
            guard forLatency || restartsForCeiling(running.pendingMaxFrameQPChange) else { continue }
            let codec = regionSlots[s].codec, r = regionSlots[s].pixelRect
            let generation = regionGeneration &+ 1
            guard let encoder = factory(codec) else { continue }
            encoder.setColorMode(colorMode)
            encoder.setTargetFrameRate(highRefreshNegotiated ? 120 : 60)
            encoder.setLatencyPriority(policyPreferSmoothness)
            guard encoder.start(width: r.w, height: r.h, onFrame: { [weak self] data, sync, config in
                self?.videoEncoderDelivered(slotIndex: s, generation: generation, data: data, sync: sync, config: config)
            }) else {
                regionUpgradeFailed = true // the stream it has goes on
                return
            }
            regionSlots[s].encoder?.stop()
            if regionSlots[s].startSent { regionSlots[s].shownGeneration = regionSlots[s].generation }
            regionGeneration = generation
            regionSlots[s].generation = generation
            beginRegionStream(slotIndex: s, encoder: encoder, codec: codec, nowUS: nowUS)
            if forLatency { stats.videoLatencyRestarts += 1 } else { stats.videoCeilingRestarts += 1 }
            traceDrag("region encoder restart slot=\(s) tick=\(videoTickCounter) low=\(policyPreferSmoothness) maxQP=\(regionMaxFrameQP ?? 0)")
            _ = submitTickFrames(want0: s == 0, sync0: s == 0, want1: s == 1, sync1: s == 1)
        }
    }

    /// Hitlessly steps a live single-region `GSC4` stream down to 2-region spatial tandem (when
    /// eligible) or the next negotiated codec (`AV1` or hardware `HEVC`) once
    /// `VideoRegionEncoder.isComputeOverloaded` latches after sustained Tier-2 GPU overload (§4.6).
    ///
    /// Mirrors `upgradeRegionCodec`: starts the replacement encoder(s) in place under a new
    /// generation (`VIDEO_START` + sync frame over the existing overlay, zero `VIDEO_STOP` and
    /// zero lossless tile repaint), and sets `gsc4UnavailableForCurrentGrid = true` so subsequent
    /// regions on this grid form directly on the faster codec.
    func stepDownOverloadedGSC4(nowUS: UInt64) {
        guard regionActive,
              regionActiveCount == 1,
              regionSlots[0].active,
              regionSlots[0].codec == VideoCodec.gsc4,
              regionSlots[0].encoder?.isComputeOverloaded == true,
              !gsc4UnavailableForCurrentGrid,
              !contentPaused,
              let factory = videoEncoderFactory else { return }
        guard negotiatedVideoCodecs.contains(where: { $0 != VideoCodec.gsc4 }) else { return }

        let r = regionPixelRect
        let box = regionTileBox
        let ts = TileGrid.tileSize
        let targetHz = highRefreshNegotiated ? 120 : 60

        gsc4UnavailableForCurrentGrid = true
        gsc4StepDownAtUS = max(nowUS, 1)

        if canFormTandem(w: r.w, h: r.h, r0: box.r0, r1: box.r1),
           let av1Enc = factory(VideoCodec.av1),
           let hevcEnc = factory(VideoCodec.hevc) {
            let splitRow = box.r0 + (box.r1 - box.r0 + 1) / 2
            let h0 = (splitRow - box.r0) * ts
            let h1 = r.h - h0
            if h0 >= ts, h1 >= ts, h0 & 1 == 0, h1 & 1 == 0 {
                let gen0 = regionGeneration &+ 1
                let gen1 = gen0 &+ 1
                hevcEnc.setColorMode(colorMode)
                hevcEnc.setTargetFrameRate(targetHz)
                hevcEnc.setLatencyPriority(policyPreferSmoothness)
                av1Enc.setColorMode(colorMode)
                av1Enc.setTargetFrameRate(targetHz)
                av1Enc.setLatencyPriority(policyPreferSmoothness)
                let ok0 = hevcEnc.start(width: r.w, height: h0, onFrame: { [weak self] data, sync, config in
                    self?.videoEncoderDelivered(slotIndex: 0, generation: gen0, data: data, sync: sync, config: config)
                })
                let ok1 = ok0 && av1Enc.start(width: r.w, height: h1, onFrame: { [weak self] data, sync, config in
                    self?.videoEncoderDelivered(slotIndex: 1, generation: gen1, data: data, sync: sync, config: config)
                })
                if ok0 && ok1 {
                    let sbCols = (r.w + 63) / 64
                    let sbRows = (r.h + 63) / 64
                    regionSlots[0].encoder?.stop()
                    if regionSlots[0].startSent { regionSlots[0].shownGeneration = regionSlots[0].generation }
                    regionGeneration = gen1
                    regionActiveCount = 2
                    regionSplitRow = splitRow
                    videoRate.maxRateBytesPerSecond = 2 * VideoRateController.maxRate

                    regionSlots[0].active = true
                    regionSlots[0].generation = gen0
                    regionSlots[0].tileBox = (box.c0, box.r0, box.c1, splitRow - 1)
                    regionSlots[0].pixelRect = (r.x, r.y, r.w, h0)
                    regionSlots[0].pixelByteOffset = 0
                    regionSlots[0].changedOffset = 0
                    regionSlots[0].changedCount = (splitRow - box.r0) * sbCols

                    regionSlots[1].active = true
                    regionSlots[1].generation = gen1
                    regionSlots[1].tileBox = (box.c0, splitRow, box.c1, box.r1)
                    regionSlots[1].pixelRect = (r.x, r.y + h0, r.w, h1)
                    regionSlots[1].pixelByteOffset = h0 * r.w * 4
                    regionSlots[1].changedOffset = (splitRow - box.r0) * sbCols
                    regionSlots[1].changedCount = (sbRows - (splitRow - box.r0)) * sbCols
                    regionSlots[1].shownGeneration = nil

                    if let map = regionChanged {
                        map.baseAddress!.initialize(repeating: 0, count: sbCols * sbRows)
                    }
                    beginRegionStream(slotIndex: 0, encoder: hevcEnc, codec: VideoCodec.hevc, nowUS: nowUS)
                    beginRegionStream(slotIndex: 1, encoder: av1Enc, codec: VideoCodec.av1, nowUS: nowUS)
                    updateVideoRateBounds()
                    stats.videoCodecStepDowns += 1
                    onVideoCodecChanged?(activeVideoCodec)
                    traceDrag("region step-down gsc4 to tandem tick=\(videoTickCounter) bytesOut=\(stats.bytesOut)")
                    submitInitialFrames()
                    return
                }
                if ok0 { hevcEnc.stop() }
            }
        }

        let generation = regionGeneration &+ 1
        var started: (encoder: any VideoRegionEncoder, codec: UInt8)?
        let stepDownCandidates = allowedVideoCodecs.filter { $0 != VideoCodec.gsc4 }
        for codec in stepDownCandidates {
            guard let encoder = factory(codec) else { continue }
            encoder.setColorMode(colorMode)
            encoder.setTargetFrameRate(targetHz)
            encoder.setLatencyPriority(policyPreferSmoothness)
            if encoder.start(width: r.w, height: r.h, onFrame: { [weak self] data, sync, config in
                self?.videoEncoderDelivered(slotIndex: 0, generation: generation, data: data, sync: sync, config: config)
            }) {
                started = (encoder, codec)
                break
            }
        }
        guard let next = started else {
            gsc4UnavailableForCurrentGrid = false
            gsc4StepDownAtUS = 0
            return
        }

        regionSlots[0].encoder?.stop()
        if regionSlots[0].startSent { regionSlots[0].shownGeneration = regionSlots[0].generation }
        regionGeneration = generation
        regionSlots[0].generation = generation
        beginRegionStream(slotIndex: 0, encoder: next.encoder, codec: next.codec, nowUS: nowUS)
        updateVideoRateBounds()
        stats.videoCodecStepDowns += 1
        onVideoCodecChanged?(next.codec)
        traceDrag("region codec step-down tick=\(videoTickCounter) codec=\(next.codec) bytesOut=\(stats.bytesOut)")
        submitInitialFrames()
    }

    /// Hitlessly steps an overloaded `AV1` stream down to hardware `HEVC` once
    /// `VideoRegionEncoder.isComputeOverloaded` latches after sustained Tier-2 GPU/CPU
    /// overload (`>= 85 ms/frame` across 4 consecutive substantial frames, §4.6).
    ///
    /// Sets `av1UnavailableForCurrentGrid = true` (filtered out of `allowedVideoCodecs`)
    /// so the 1 Hz `upgradeRegionCodec` loop never bounces the live `HEVC` region back
    /// onto `AV1` and subsequent regions on this grid form directly on `HEVC`.
    func stepDownOverloadedAV1(nowUS: UInt64) {
        guard regionActive,
              !av1UnavailableForCurrentGrid,
              !contentPaused,
              let factory = videoEncoderFactory else { return }
        let overloadedSlot: Int
        if regionActiveCount == 1,
           regionSlots[0].active,
           regionSlots[0].codec == VideoCodec.av1,
           regionSlots[0].encoder?.isComputeOverloaded == true {
            overloadedSlot = 0
        } else if regionActiveCount == 2,
                  regionSlots[1].active,
                  regionSlots[1].codec == VideoCodec.av1,
                  regionSlots[1].encoder?.isComputeOverloaded == true {
            overloadedSlot = 1
        } else {
            return
        }

        let targetHz = highRefreshNegotiated ? 120 : 60
        let slotRect = regionSlots[overloadedSlot].pixelRect
        av1UnavailableForCurrentGrid = true

        let candidates: [UInt8]
        if overloadedSlot == 1 {
            candidates = negotiatedVideoCodecs.contains(VideoCodec.hevc) ? [VideoCodec.hevc] : []
        } else {
            candidates = allowedVideoCodecs.filter { $0 != VideoCodec.av1 }
        }
        guard !candidates.isEmpty else {
            av1UnavailableForCurrentGrid = false
            return
        }

        let generation = regionGeneration &+ 1
        var started: (encoder: any VideoRegionEncoder, codec: UInt8)?
        for codec in candidates {
            guard let encoder = factory(codec) else { continue }
            encoder.setColorMode(colorMode)
            encoder.setTargetFrameRate(targetHz)
            encoder.setLatencyPriority(policyPreferSmoothness)
            if encoder.start(width: slotRect.w, height: slotRect.h, onFrame: { [weak self] data, sync, config in
                self?.videoEncoderDelivered(slotIndex: overloadedSlot, generation: generation, data: data, sync: sync, config: config)
            }) {
                started = (encoder, codec)
                break
            }
        }
        guard let next = started else {
            av1UnavailableForCurrentGrid = false
            return
        }

        regionSlots[overloadedSlot].encoder?.stop()
        if regionSlots[overloadedSlot].startSent {
            regionSlots[overloadedSlot].shownGeneration = regionSlots[overloadedSlot].generation
        }
        regionGeneration = generation
        regionSlots[overloadedSlot].generation = generation
        beginRegionStream(slotIndex: overloadedSlot, encoder: next.encoder, codec: next.codec, nowUS: nowUS)
        updateVideoRateBounds()
        stats.videoCodecStepDowns += 1
        onVideoCodecChanged?(activeVideoCodec)
        traceDrag("region av1 step-down slot=\(overloadedSlot) tick=\(videoTickCounter) codec=\(next.codec) bytesOut=\(stats.bytesOut)")
        if overloadedSlot == 0 {
            submitInitialFrames()
        } else {
            _ = submitTickFrames(want0: false, sync0: false, want1: true, sync1: true)
        }
    }

    func serviceRegion(frame: UnsafeRawBufferPointer, bytesPerRow: Int,
                       dirtyRects: [DirtyRect]?, nowUS: UInt64) {
        var mayTouch = true
        // Damage from skipped ticks (missedDirty) may lie in the region:
        // without it, the region's last frame goes stale and a dissolve's
        // overlay reveal would trust it.
        let missedDamage = tickMissedDamage || missedScanAll || !missedDirtyTiles.isEmpty
        tickMissedDamage = false
        if let rects = dirtyRects, firstBatchSent, !missedDamage {
            let r = regionPixelRect
            mayTouch = rects.contains { rect in
                rect.width > 0 && rect.height > 0
                    && Int(rect.x) < r.x + r.w && Int(rect.x) + Int(rect.width) > r.x
                    && Int(rect.y) < r.y + r.h && Int(rect.y) + Int(rect.height) > r.y
            }
        }
        var totalChanged = 0
        var slot0Changed = 0
        var slot1Changed = 0
        if mayTouch, let current = regionPixels {
            // Fused in-place diff + update across all tile rows in parallel:
            // compares `frame` directly against `regionPixels`, writes only
            // differing tiles, and splits per-slot changed counts cleanly at
            // `regionSplitRow`.
            (totalChanged, slot0Changed, slot1Changed) = diffAndUpdateRegion(
                frame: frame, bytesPerRow: bytesPerRow, pixels: current, nowUS: nowUS)
            if totalChanged > 0 {
                regionPixelsCaptureUS = currentCaptureUS
            }
            if slot0Changed > 0 {
                regionSlots[0].lastPixelsCaptureUS = currentCaptureUS
            }
            if regionActiveCount >= 2 && slot1Changed > 0 {
                regionSlots[1].lastPixelsCaptureUS = currentCaptureUS
            }
        }
        let changed = totalChanged > 0
        // Seen here and not as frames are submitted: a frame a gate skips is motion too.
        if slot0Changed > 0, regionSlots[0].changedCount > 0 {
            contentCodec.noteCapture(changedShare: Double(slot0Changed) / Double(regionSlots[0].changedCount), nowUS: nowUS)
        }

        // Screen-wide quiescence bookkeeping.
        if changed {
            // A full-screen region must not live on typing. A frame
            // that touches fewer tiles than would FORM a region (caret
            // blink, keystrokes, a spinner) still ships — the change shows
            // now — but counts as quiet, so the region dissolves and the
            // lossless tile path (a few KB/s for typing vs ~0.5 Mbps of
            // HEVC) takes over. Otherwise a blinking caret alone keeps a
            // full-screen region up for a whole session.
            var quietThreshold = Self.pinnedFormMinTiles
            if regionFromColdStart && crispLANMotionGating && crispGate.isEligible(crispLinkSnapshot(nowUS: nowUS)) {
                let promoteTiles = min(768, max(Self.pinnedFormMinTiles, grid.count / 4))
                quietThreshold = promoteTiles
                if totalChanged >= promoteTiles {
                    regionColdStartHeavyStreak += 1
                    if regionColdStartHeavyStreak >= CrispMotionGate.coldStartPromoteStreak {
                        regionFromColdStart = false
                    }
                } else {
                    regionColdStartHeavyStreak = 0
                }
            }
            if totalChanged < quietThreshold {
                regionQuietTicks += 1
            } else {
                regionQuietTicks = 0
                regionLastChangeUS = nowUS
            }
        } else {
            if regionFromColdStart { regionColdStartHeavyStreak = 0 }
            regionQuietTicks += 1
        }

        // Per-slot re-sharpen & sync-request decisions.
        var wantSubmit0 = false, wantSubmit1 = false
        var forceSync0 = false, forceSync1 = false
        var refresh0 = false, refresh1 = false
        var lossless0 = false
        for s in 0..<regionActiveCount {
            let slotChanged = s == 0 ? slot0Changed : slot1Changed
            if slotChanged > 0 {
                regionSlots[s].unsubmittedChanges = true
                regionSlots[s].unsubmittedSinceUS = max(nowUS, 1)
                regionSlots[s].lastAnyChangeUS = max(nowUS, 1)
                regionSlots[s].overlayExact = false
            } else {
                pruneStaleUnsubmittedChanges(slotIndex: s, nowUS: nowUS)
            }
            let r = regionSlots[s].pixelRect
            let area = r.w * r.h
            if slotChanged > 0 || missedDamage {
                let damage = dirtyRects.map { rectDamagePixels($0, rect: r) } ?? area
                let largeDamage = damage * Self.refreshSmallUpdateDivisor >= area
                if largeDamage {
                    regionSlots[s].refreshDamagePixels += damage
                    regionSlots[s].refreshQuietSinceUS = 0
                } else if regionSlots[s].refreshQuietSinceUS == 0 {
                    regionSlots[s].refreshQuietSinceUS = nowUS
                }
                if largeDamage || slotChanged >= max(4, min(Self.pinnedFormMinTiles / 2, grid.count / 4)) {
                    regionSlots[s].lastLargeMotionUS = max(nowUS, 1)
                }
            } else if regionSlots[s].refreshQuietSinceUS == 0 {
                regionSlots[s].refreshQuietSinceUS = nowUS
            }
            let initialSync = !regionSlots[s].changesKnown && regionSlots[s].framesPending == 0
            let refresh = refreshDue(slotIndex: s, nowUS: nowUS, regionArea: area)
            let forced = initialSync || refresh || syncRequestDue(slotIndex: s)
            let hasMotion = slotChanged > 0 || regionSlots[s].unsubmittedChanges
            let refine = !hasMotion && !forced && settleRefineDue(slotIndex: s, nowUS: nowUS)
            let losslessSettle = (s == 0) && !hasMotion && !forced && !refine
                && progressiveLosslessSettleDue(slotIndex: 0, nowUS: nowUS)
            let want = hasMotion || forced || refine || losslessSettle
            let syncFlag = (hasMotion || refine || losslessSettle) ? forced : true
            if s == 0 {
                wantSubmit0 = want; forceSync0 = syncFlag; refresh0 = refresh; lossless0 = losslessSettle
            } else {
                wantSubmit1 = want; forceSync1 = syncFlag; refresh1 = refresh
            }
        }

        if wantSubmit0 || wantSubmit1 {
            let staticHeal0 = wantSubmit0 && !(slot0Changed > 0 || regionSlots[0].unsubmittedChanges)
            let staticHeal1 = wantSubmit1 && regionActiveCount >= 2 && !(slot1Changed > 0 || regionSlots[1].unsubmittedChanges)
            let submitted = submitTickFrames(
                want0: wantSubmit0, sync0: forceSync0, refresh0: refresh0,
                staticHeal0: staticHeal0, losslessSettle0: lossless0,
                want1: wantSubmit1, sync1: forceSync1, refresh1: refresh1, staticHeal1: staticHeal1)
            if submitted.0 && refresh0 { stats.videoRefreshes += 1 }
            if submitted.1 && refresh1 { stats.videoRefreshes += 1 }
        }
        handOffStillTiles(nowUS: nowUS)
    }

    /// Region tiles that have been still for `handoffStillUS` and still show
    /// video go back to their exact canvas copy: REVEAL (on the ordered
    /// video stream, after every frame that claimed them) when the canvas
    /// already holds this content, else a lossless record through the tile
    /// path (`handoffDue`), which wins at the viewer by being newer than
    /// the claim.
    func handOffStillTiles(nowUS: UInt64) {
        guard handoffActive, !keepsPersistentGSC4AcrossQuiescence, let pixels = regionPixels else { return }
        let overall = regionPixelRect
        // Hashing is the cost here (16 KB a tile): only tiles that could be
        // revealed are hashed, and at most `handoffHashesPerTick` a tick across
        // all active slots.
        var hashBudget = Self.handoffHashesPerTick
        for s in 0..<regionActiveCount {
            guard regionSlots[s].startSent else { continue }
            let slotRevealAllowed = !regionSlots[s].syncRequestPending
                && regionSlots[s].pendingSyncs == 0
                && regionSlots[s].framesPending == 0
                && !regionSlots[s].unsubmittedChanges
            // Records only while something keeps the region alive (a real
            // change within the last second): a region whose motion stopped is
            // about to dissolve, and its dissolve repaints the same tiles for
            // about half the bytes (photos' final settle: 9 MB vs 20 MB).
            let quietSince = regionSlots[s].refreshQuietSinceUS
            let recordsAllowed = !keepsPersistentGSC4AcrossQuiescence
                && quietSince != 0 && nowUS &- quietSince >= Self.handoffRecordQuietUS
                && nowUS &- regionLastChangeUS < Self.handoffRecordActiveUS
            guard slotRevealAllowed || recordsAllowed else { continue }
            let (c0, r0, c1, r1) = regionSlots[s].tileBox
            var reveal: [UInt8] = []
            var revealed = 0
            for row in r0...r1 {
                for col in c0...c1 {
                    let idx = row * grid.cols + col
                    guard videoShown[idx],
                          !claimPending[idx],
                          nowUS &- regionTileChangedUS[idx] >= handoffStillUS else { continue }
                    let t = ledger[idx]
                    guard t.inflightSeq == 0 else { continue } // its confirmation decides
                    let hasClaimInFlight = regionSlots[s].claimsInFlight.contains { $0.contains(Int32(idx)) }
                    guard !hasClaimInFlight else { continue }
                    if t.ackedHash != 0 && stillHash[idx] == 0 {
                        guard hashBudget > 0 else { continue }
                        hashBudget -= 1
                        let (x, y, tw, th) = grid.rect(of: idx)
                        stillHash[idx] = XXH64.hashRows(frame: UnsafeRawBufferPointer(pixels),
                                                        bytesPerRow: overall.w * 4,
                                                        x: x - overall.x, y: y - overall.y, tw: tw, th: th)
                    }
                    if t.ackedHash != 0 && t.ackedHash == stillHash[idx] {
                        if slotRevealAllowed {
                            // Free: the canvas already holds it — no backoff.
                            if reveal.isEmpty { reveal = [UInt8](repeating: 0, count: (grid.count + 7) / 8) }
                            reveal[idx >> 3] |= 1 << UInt8(idx & 7)
                            videoShown[idx] = false
                            handoffDue[idx] = false
                            ledger.clearOwed(idx)
                            revealed += 1
                        }
                    } else if recordsAllowed && !handoffDue[idx],
                              nowUS &- regionTileChangedUS[idx] >= max(handoffStillUS, handoffBackoffUS[idx]) {
                        handoffDue[idx] = true
                        ledger.scheduleRepaint(idx)
                    }
                }
            }
            if revealed > 0,
               sendVideoMessage(.reveal(region: regionSlots[s].id,
                                        generation: regionSlots[s].generation,
                                        tiles: reveal)) {
                stats.overlayHandoffReveals += revealed
            }
        }
    }

    /// A lossless copy of `idx` sent in batch `seq` was confirmed: if it is
    /// at least as new as the frame that last claimed the tile, the viewer
    /// now shows that exact copy (LWW: records win ties with video).
    func noteExactCopyConfirmed(_ idx: Int, seq: UInt32) {
        guard idx < videoShown.count else { return }
        if videoShown[idx] && !Serial.newer(videoClaimSeq[idx], than: seq) {
            videoShown[idx] = false
            recordHandoffUS[idx] = max(lastEncodeNowUS, 1)
            stats.overlayHandoffRecords += 1
        }
        handoffDue[idx] = false // still owed? the next handoff pass re-decides
    }

    /// A re-sharpening keyframe is owed for `regionSlots[s]`: the slot has been
    /// quiet for a while after large changes (or the budget has grown well past
    /// the one the last keyframe was coded under), and the last keyframe wasn't
    /// recent.
    func refreshDue(slotIndex s: Int, nowUS: UInt64, regionArea: Int) -> Bool {
        guard !keepsPersistentGSC4AcrossQuiescence else { return false }
        guard regionSlots[s].startSent, regionSlots[s].refreshQuietSinceUS != 0,
              nowUS &- regionSlots[s].refreshQuietSinceUS >= Self.refreshQuietUS,
              nowUS &- regionSlots[s].lastRegionSyncUS >= Self.refreshMinIntervalUS,
              // Only while something still keeps the region alive (the
              // handoff's own test). Once nothing has, the region is
              // counting down to its dissolve, whose lossless repaint makes
              // it exact anyway: a keyframe then is a full-screen burst
              // for a second or two of sharper video.
              nowUS &- regionLastChangeUS < Self.handoffRecordActiveUS else { return false }
        let damaged = regionSlots[s].refreshDamagePixels * Self.refreshDamageDivisor >= max(1, regionArea)
        let cap = effectiveBitrateCap(for: s) ?? Int.max
        let budgetGrew = regionSlots[s].capAtLastSync > 0
            && cap / Self.refreshCapGrowth >= regionSlots[s].capAtLastSync
        return damaged || budgetGrew
    }

    /// True when `regionSlots[s]` holds unrefined high-`Q` `GSC4` motion distortion and
    /// has paused for at least `gscSettleRefineUS` (180 ms) with enough time left before
    /// quiescence dissolve to warrant a single low-`Q` non-sync inter refinement pass.
    func settleRefineDue(slotIndex s: Int, nowUS: UInt64) -> Bool {
        guard regionSlots[s].active,
              regionSlots[s].startSent,
              regionSlots[s].framesPending == 0,
              !isUltraThinVideoRegime,
              let enc = regionSlots[s].encoder,
              enc.needsPostMotionRefine,
              regionSlots[s].lastLargeMotionUS != 0,
              Self.elapsedUS(nowUS, since: regionSlots[s].lastLargeMotionUS)
                >= (enc.refinesSoonAfterMotion ? Self.gscBriefMotionRefineUS : Self.gscSettleRefineUS),
              // (a coarse refine asks for another: leave the link time to take the first)
              regionSlots[s].lastRefineSubmitUS == 0
                || Self.elapsedUS(nowUS, since: regionSlots[s].lastRefineSubmitUS) >= Self.gscSettleRefineUS else {
            return false
        }
        // The exact slices finish the job better once they may start.
        if regionSlots[s].lastRefineSubmitUS > regionSlots[s].lastLargeMotionUS,
           progressiveLosslessSettleDue(slotIndex: s, nowUS: nowUS) { return false }
        if !keepsPersistentGSC4AcrossQuiescence {
            let quietLimitUS = effectiveRegionQuietUSLimit(nowUS: nowUS)
            let elapsedQuietUS = Self.elapsedUS(nowUS, since: regionLastChangeUS)
            if elapsedQuietUS &+ 250_000 >= quietLimitUS { return false }
            if !highRefreshNegotiated {
                let tickLimit = effectiveRegionQuietTicksLimit(nowUS: nowUS)
                if regionQuietTicks + 12 >= tickLimit { return false }
            }
        }
        return true
    }

    /// True when persistent `GSC4` (`regionSlots[0]`) owes a progressive `q = 1` lossless
    /// inter settle slice after `gscLosslessSettleQuietUS` (`700 ms`) of complete stillness
    /// and the video transport + `VideoRateController` have clean headroom (§4.6, `INV-8`).
    func progressiveLosslessSettleDue(slotIndex s: Int, nowUS: UInt64) -> Bool {
        guard s == 0,
              keepsPersistentGSC4AcrossQuiescence,
              regionSlots[0].startSent,
              regionSlots[0].changesKnown,
              regionSlots[0].framesPending == 0,
              !regionSlots[0].unsubmittedChanges,
              !regionSlots[0].syncRequestPending,
              let enc = regionSlots[0].encoder,
              enc.needsLosslessSettle else {
            return false
        }
        let tickNowUS = max(lastEncodeNowUS, max(latestEngineNowUS, nowUS))
        let lastChange = regionSlots[0].lastAnyChangeUS > 0 ? regionSlots[0].lastAnyChangeUS : regionFormedAtUS
        let lastSlice = regionSlots[0].lastLosslessSettleSubmitUS
        guard Self.elapsedUS(tickNowUS, since: lastChange) >= losslessSettleQuietUS(nowUS: tickNowUS) else {
            return false
        }
        let intervalUS = policyPreferSmoothness ? Self.smoothSettleSliceIntervalUS : Self.gscLosslessSettleSliceIntervalUS
        if lastSlice != 0, Self.elapsedUS(tickNowUS, since: lastSlice) < intervalUS {
            return false
        }
        let backlog = transport.videoBacklogBytes
        guard backlog == 0 else { return false }
        if let netQ = videoNetworkQueueUS, netQ >= VideoRateController.queueHighUS {
            return false
        }
        let inFlight: Int? = transport.tracksVideoInFlight ? transport.videoInFlightBytes : nil
        return videoRate.wouldAllowFrame(
            nowUS: tickNowUS,
            backlogBytes: backlog,
            pendingBytes: pendingVideoBytes,
            networkQueueUS: videoSmoothedQueueUS,
            freshQueueUS: freshQueueSignal ? videoPingQueueUS : nil,
            inFlightBytes: inFlight
        )
    }

    /// How long the screen has to be still before an exact slice goes (§4.6): less with Prefer Smooth Motion,
    /// unless a settle lately had much to send.
    func losslessSettleQuietUS(nowUS: UInt64) -> UInt64 {
        let long = settleLeftMuchUS != 0 && Self.elapsedUS(nowUS, since: settleLeftMuchUS) < Self.smoothSettleRetryUS
        return policyPreferSmoothness && !long ? Self.smoothSettleQuietUS : Self.gscLosslessSettleQuietUS
    }

    /// Number of non-exact `32×32` superblocks to wake in the next `q = 1` progressive settle
    /// slice so each slice targets `~gscLosslessSettleSliceTargetUS` (`160 ms`) of wire flight,
    /// keeping resumed motion preemption to a single short flight even on constrained WAN links.
    func progressiveLosslessSettleSliceBudget(slotIndex s: Int) -> Int {
        let r = regionSlots[s].pixelRect
        let totalSB32 = max(1, ((r.w + 31) / 32) * ((r.h + 31) / 32))
        var rateBytesPerSec = videoRate.maxRateBytesPerSecond
        if let capBps = effectiveBitrateCap(for: s), capBps > 0 {
            rateBytesPerSec = min(rateBytesPerSec, max(10_000, capBps / 8))
        }
        if case let .capped(bytes) = rateLimit, bytes > 0 {
            rateBytesPerSec = min(rateBytesPerSec, bytes)
        }
        let targetSliceBytes = max(
            20_480,
            Int(UInt64(rateBytesPerSec) &* Self.gscLosslessSettleSliceTargetUS / 1_000_000)
        )
        let estPerSB = max(96, min(2048, regionSlots[s].estimatedLosslessBytesPerSB32))
        let tier = regionSlots[s].encoder?.adaptiveEffortTier ?? 0
        let computeCeiling = tier >= 2 ? 768 : (tier == 1 ? 1600 : 3600)
        let minFloor = min(totalSB32, 32)
        return max(minFloor, min(totalSB32, min(computeCeiling, targetSliceBytes / estPerSB)))
    }

    /// Synchronizes per-tile host observations once `GSC4` reaches `sb_non_exact == 0` at `q = 1`:
    /// clears owed/pending-lossy obligations and records `lastObservedHash[idx]` from `regionPixels`,
    /// while preserving `TileLedger.ackedHash` honestly (`VIDEO_FRAME` writes the Viewer's overlay,
    /// never `ViewerEngine.canvas`, so any later forced dissolve still repaints unwritten `ackedHash == 0` tiles).
    func noteSlotSettledLosslessly(slotIndex s: Int) {
        guard s < regionActiveCount,
              regionSlots[s].active,
              let pixels = regionPixels else { return }
        let overall = regionPixelRect
        let (c0, r0, c1, r1) = regionSlots[s].tileBox
        for row in r0...r1 {
            for col in c0...c1 {
                let idx = row * grid.cols + col
                let (x, y, tw, th) = grid.rect(of: idx)
                let h = XXH64.hashRows(
                    frame: UnsafeRawBufferPointer(pixels),
                    bytesPerRow: overall.w * 4,
                    x: x - overall.x,
                    y: y - overall.y,
                    tw: tw,
                    th: th
                )
                lastObservedHash[idx] = h
                handoffDue[idx] = false
                ledger.clearOwed(idx)
                ledger.clearLossyPendingForExactOverlay(idx)
            }
        }
        regionSlots[s].refreshDamagePixels = 0
        regionSlots[s].capAtLastSync = effectiveBitrateCap(for: s) ?? Int.max
        if !regionSlots[s].overlayExact {
            regionSlots[s].overlayExact = true
            stats.gscLosslessSettlesCompleted += 1
        }
    }

    /// SYNC_REQUEST (§3.5), viewer → host: the viewer's decoder for
    /// (region, generation) can't decode and waits for a sync frame. Only a
    /// live slot's current generation counts — a stale request (dissolved or
    /// re-formed, and a new generation starts on a sync frame anyway) or one
    /// before START is ignored.
    func noteSyncRequest(region: UInt8, generation: UInt32) {
        let s = Int(region)
        guard state == .running, s < regionActiveCount,
              regionSlots[s].active, regionSlots[s].startSent,
              generation == regionSlots[s].generation else {
            stats.videoSyncRequestsIgnored += 1
            return
        }
        stats.videoSyncRequests += 1
        regionSlots[s].syncRequestPending = true
        regionSlots[s].overlayExact = false
    }

    /// A SYNC_REQUEST is owed on `regionSlots[s]` and the rate limit allows answering it now.
    func syncRequestDue(slotIndex s: Int) -> Bool {
        let refNowUS = max(lastEncodeNowUS, latestEngineNowUS)
        return regionSlots[s].syncRequestPending
            && (regionSlots[s].lastRequestedSyncUS == 0
                || Self.elapsedUS(refNowUS, since: regionSlots[s].lastRequestedSyncUS) >= Self.syncRequestMinIntervalUS)
    }

    /// Answering a SYNC_REQUEST on `regionSlots[s]`: the viewer dropped every
    /// frame since its decoder broke, claims included, so a tile the host
    /// believes shows video may show stale overlay pixels — or its old canvas
    /// copy — there. The sync frame claims all of those again (tiles already
    /// back on their exact canvas copy stay there).
    func reclaimShownTiles(slotIndex s: Int) {
        let (c0, r0, c1, r1) = regionSlots[s].tileBox
        for row in r0...r1 {
            for col in c0...c1 {
                let idx = row * grid.cols + col
                guard videoShown[idx], !claimPending[idx] else { continue }
                claimPending[idx] = true
                regionSlots[s].claimPendingTiles.append(Int32(idx))
            }
        }
    }

    /// Pixels of `rects` inside `rect` (overlaps may count twice).
    func rectDamagePixels(_ rects: [DirtyRect], rect r: (x: Int, y: Int, w: Int, h: Int)) -> Int {
        var total = 0
        for rect in rects {
            let x0 = max(Int(rect.x), r.x), x1 = min(Int(rect.x) + Int(rect.width), r.x + r.w)
            let y0 = max(Int(rect.y), r.y), y1 = min(Int(rect.y) + Int(rect.height), r.y + r.h)
            if x1 > x0 && y1 > y0 { total += (x1 - x0) * (y1 - y0) }
        }
        return total
    }

    /// Parallel fused diff + in-place update job: each worker band owns disjoint
    /// rows of `pixels`, disjoint slices of `tileFlags`, and its own `bandCounts[band]`.
    private struct RegionDiffJob: @unchecked Sendable {
        let frameBase: UnsafeRawPointer
        let bytesPerRow: Int
        let pixelsBase: UnsafeMutableRawPointer
        let rx: Int, ry: Int, rw: Int, rh: Int
        let c0: Int, r0: Int, cols: Int
        let tileFlagsBase: UnsafeMutablePointer<UInt8>
        let bandCountsBase: UnsafeMutablePointer<Int>

        func run(_ band: Int) {
            let ts = TileGrid.tileSize
            let row = r0 + band
            let bandTop = max(row * ts, ry)
            let bandBottom = min((row + 1) * ts, ry + rh)
            let dstStride = rw * 4
            let bandFlags = tileFlagsBase.advanced(by: band * cols)
            bandFlags.initialize(repeating: 0, count: cols)
            var marked = 0
            for y in bandTop..<bandBottom {
                let srcRow = frameBase.advanced(by: y * bytesPerRow + rx * 4)
                let dstRow = pixelsBase.advanced(by: (y - ry) * dstStride)
                if marked == cols {
                    dstRow.copyMemory(from: srcRow, byteCount: dstStride)
                    continue
                }
                guard memcmp(srcRow, dstRow, dstStride) != 0 else { continue }
                var copyStart = -1
                for i in 0..<cols {
                    let x0 = max((c0 + i) * ts, rx) - rx
                    let x1 = min((c0 + i + 1) * ts, rx + rw) - rx
                    let off = x0 * 4
                    let len = (x1 - x0) * 4
                    var needCopy = bandFlags[i] != 0
                    if !needCopy && memcmp(srcRow.advanced(by: off), dstRow.advanced(by: off), len) != 0 {
                        bandFlags[i] = 1
                        marked += 1
                        needCopy = true
                    }
                    if needCopy {
                        if copyStart < 0 { copyStart = off }
                    } else if copyStart >= 0 {
                        dstRow.advanced(by: copyStart).copyMemory(
                            from: srcRow.advanced(by: copyStart), byteCount: off - copyStart)
                        copyStart = -1
                    }
                }
                if copyStart >= 0 {
                    dstRow.advanced(by: copyStart).copyMemory(
                        from: srcRow.advanced(by: copyStart), byteCount: dstStride - copyStart)
                }
            }
            bandCountsBase[band] = marked
        }
    }

    /// Compares `frame` directly against `pixels` (`regionPixels`) across tile-row
    /// bands in parallel, copying only differing tile spans into `pixels` in place.
    /// Returns total and per-slot changed tile counts and updates `regionChanged`
    /// plus per-slot handoff claims.
    func diffAndUpdateRegion(frame: UnsafeRawBufferPointer, bytesPerRow: Int,
                             pixels: UnsafeMutableRawBufferPointer, nowUS: UInt64) -> (Int, Int, Int) {
        let r = regionPixelRect
        let (c0, r0, c1, r1) = regionTileBox
        let rowCount = r1 - r0 + 1
        let cols = c1 - c0 + 1
        let ts = TileGrid.tileSize
        regionTileChangedBuf.withUnsafeMutableBufferPointer { flagsBuf in
            regionBandCounts.withUnsafeMutableBufferPointer { countsBuf in
                let job = RegionDiffJob(
                    frameBase: frame.baseAddress!, bytesPerRow: bytesPerRow,
                    pixelsBase: pixels.baseAddress!,
                    rx: r.x, ry: r.y, rw: r.w, rh: r.h,
                    c0: c0, r0: r0, cols: cols,
                    tileFlagsBase: flagsBuf.baseAddress!,
                    bandCountsBase: countsBuf.baseAddress!
                )
                if rowCount >= 4 {
                    DispatchQueue.concurrentPerform(iterations: rowCount) { job.run($0) }
                } else {
                    for band in 0..<rowCount { job.run(band) }
                }
            }
        }
        var totalCount = 0
        var slot0Count = 0
        var slot1Count = 0
        let sbCols = (r.w + 63) / 64
        let isTandem = regionActiveCount == 2
        for band in 0..<rowCount {
            let marked = regionBandCounts[band]
            guard marked > 0 else { continue }
            totalCount += marked
            let row = r0 + band
            let slotIndex = (isTandem && row >= regionSplitRow) ? 1 : 0
            if slotIndex == 0 { slot0Count += marked } else { slot1Count += marked }
            let bandBase = band * cols
            if let map = regionChanged {
                let bandTop = max(row * ts, r.y), bandBottom = min((row + 1) * ts, r.y + r.h)
                let sy0 = (bandTop - r.y) / 64, sy1 = (bandBottom - 1 - r.y) / 64
                for c in 0..<cols where regionTileChangedBuf[bandBase + c] != 0 {
                    let x0 = max((c0 + c) * ts, r.x) - r.x, x1 = min((c0 + c + 1) * ts, r.x + r.w) - r.x
                    for sy in sy0...sy1 {
                        for sx in x0 / 64...(x1 - 1) / 64 { map[sy * sbCols + sx] = 1 }
                    }
                }
            }
            guard handoffActive else { continue }
            for c in 0..<cols where regionTileChangedBuf[bandBase + c] != 0 {
                let idx = row * grid.cols + c0 + c
                regionTileChangedUS[idx] = nowUS
                stillHash[idx] = 0
                handoffDue[idx] = false
                ledger.clearOwed(idx)
                if !claimPending[idx] {
                    claimPending[idx] = true
                    regionSlots[slotIndex].claimPendingTiles.append(Int32(idx))
                }
            }
        }
        return (totalCount, slot0Count, slot1Count)
    }

    /// The frame just handed to `regionSlots[s]`'s encoder carries its pending claims.
    func takePendingClaims(slotIndex s: Int) {
        var buffer = regionSlots[s].claimBufferPool.popLast() ?? ContiguousArray<Int32>()
        buffer.removeAll(keepingCapacity: true)
        for t in regionSlots[s].claimPendingTiles {
            claimPending[Int(t)] = false
            buffer.append(t)
        }
        regionSlots[s].claimPendingTiles.removeAll(keepingCapacity: true)
        regionSlots[s].claimsInFlight.append(buffer)
    }

    /// Claims of a frame that never made it (dropped encode): they ride the next one.
    func returnClaims(_ buffer: ContiguousArray<Int32>, slotIndex s: Int) {
        for t in buffer where !claimPending[Int(t)] {
            claimPending[Int(t)] = true
            regionSlots[s].claimPendingTiles.append(t)
        }
        recycleClaims(buffer, slotIndex: s)
    }

    func recycleClaims(_ buffer: ContiguousArray<Int32>, slotIndex s: Int) {
        if regionSlots[s].claimBufferPool.count < 8 { regionSlots[s].claimBufferPool.append(buffer) }
    }

    /// A new generation (formation / upgrade): its first frame claims
    /// everything, so queued claims are moot.
    func resetClaimsInFlight(slotIndex s: Int) {
        while let buffer = regionSlots[s].claimsInFlight.popLast() { recycleClaims(buffer, slotIndex: s) }
    }

    /// `claimed` (grid tile indices) as region-relative runs over `regionSlots[s].tileBox`.
    func claimRuns(_ claimed: ContiguousArray<Int32>, slotIndex s: Int) -> [VideoClaims.TileRun] {
        let (c0, r0, c1, _) = regionSlots[s].tileBox
        let cols = c1 - c0 + 1
        var rel = claimed.map { t -> UInt32 in
            let idx = Int(t)
            return UInt32((idx / grid.cols - r0) * cols + (idx % grid.cols - c0))
        }
        rel.sort()
        var runs: [VideoClaims.TileRun] = []
        for v in rel {
            if let last = runs.last, last.start + last.count == v {
                runs[runs.count - 1].count += 1
            } else if runs.last.map({ $0.start + $0.count > v }) != true {
                runs.append(.init(start: v, count: 1))
            }
        }
        return runs
    }

    /// Estimated encoded bytes of frames already submitted to active async
    /// encoder(s) and not yet delivered.
    var pendingVideoBytes: Int {
        var total = 0
        for s in 0..<regionActiveCount { total += regionSlots[s].pendingVideoBytes }
        return total
    }

    func isSlotEncoderFull(_ s: Int) -> Bool {
        guard s < regionActiveCount, let enc = regionSlots[s].encoder else { return true }
        return regionSlots[s].framesPending >= min(max(1, enc.maxPendingFrames), Self.videoPendingFramesCap)
    }

    /// Pre-gates 100 Hz timer-driven flushes of `unsubmittedChanges` so waiting on an in-flight
    /// encode, ultra-thin frame interval, transport backlog, or `videoRate` token refill never
    /// inflates skip counters or `qualityWindowAttempts`.
    func canFlushUnsubmittedOnTimer(slotIndex s: Int, nowUS: UInt64) -> Bool {
        let tickNowUS = max(lastEncodeNowUS, max(latestEngineNowUS, nowUS))
        guard s < regionActiveCount else { return false }
        pruneStaleUnsubmittedChanges(slotIndex: s, nowUS: tickNowUS)
        guard regionSlots[s].active,
              regionSlots[s].changesKnown,
              regionSlots[s].unsubmittedChanges,
              !isSlotEncoderFull(s) else { return false }
        if isUltraThinVideoRegime,
           regionSlots[s].lastSubmitUS != 0,
           Self.elapsedUS(tickNowUS, since: regionSlots[s].lastSubmitUS) < Self.ultraThinFrameIntervalUS {
            return false
        }
        let backlog = transport.videoBacklogBytes
        let inFlight: Int? = transport.tracksVideoInFlight ? transport.videoInFlightBytes : nil
        return videoRate.wouldAllowFrame(
            nowUS: tickNowUS,
            backlogBytes: backlog,
            pendingBytes: pendingVideoBytes,
            networkQueueUS: videoSmoothedQueueUS,
            freshQueueUS: freshQueueSignal ? videoPingQueueUS : nil,
            inFlightBytes: inFlight
        )
    }

    /// Submits initial sync frames for all active slots (formation / upgrade).
    func submitInitialFrames() {
        _ = submitTickFrames(want0: regionActiveCount >= 1, sync0: true,
                             want1: regionActiveCount >= 2, sync1: true)
    }

    /// Newest-wins pacing (the video-path INV-4) across 1 or 2 active slots:
    /// `videoRate.observe` and quality pressure run once per capture tick; each
    /// wanting slot then submits independently whenever its own encoder pipeline
    /// and the shared transport backlog/pacing gate allow it.
    func submitTickFrames(want0: Bool, sync0: Bool, refresh0: Bool = false, staticHeal0: Bool = false,
                          losslessSettle0: Bool = false,
                          want1: Bool, sync1: Bool, refresh1: Bool = false, staticHeal1: Bool = false) -> (Bool, Bool) {
        guard regionPixels != nil else { return (false, false) }
        let tickNowUS = max(lastEncodeNowUS, latestEngineNowUS)
        let backlog = transport.videoBacklogBytes
        if backlog == 0 && lastLossyFirstPaintBytes != 0 {
            lastLossyFirstPaintBytes = 0
        }
        let backoffsBefore = videoRate.backoffs
        let inFlight: Int? = transport.tracksVideoInFlight ? transport.videoInFlightBytes : nil
        updateVideoRateFloor()
        if videoRate.observe(nowUS: tickNowUS, backlogBytes: backlog, networkQueueUS: videoSmoothedQueueUS,
                             freshQueueUS: freshQueueSignal ? videoPingQueueUS : nil,
                             linkCapacity: effectiveVideoLinkCapacity(nowUS: tickNowUS),
                             inFlightBytes: inFlight) {
            applyBitrateCaps()
        } else if regionActiveCount == 1,
                  regionSlots[0].codec == VideoCodec.gsc4,
                  videoRate.rate == 0 {
            let liveCap = effectiveBitrateCap(for: 0)
            if !regionSlots[0].hasAppliedBitrateCap || liveCap != regionSlots[0].lastAppliedBitrateCap {
                applyBitrateCaps()
            }
        }
        // A real network-queue backoff (both smoothed and fresh queue > 60 ms
        // while actively offering) proves the path's bottleneck is full even
        // when a deep router buffer keeps `transport.videoBacklogBytes == 0`.
        if videoRate.backoffs > backoffsBefore {
            noteLimited(nowUS: tickNowUS)
        }

        func isFirstColdSync(_ s: Int, want: Bool, forceSync: Bool) -> Bool {
            want && forceSync && lastLossyFirstPaintBytes > 0
                && s < regionActiveCount
                && !regionSlots[s].startSent
                && !regionSlots[s].changesKnown
                && regionSlots[s].framesPending == 0
        }

        let full0 = want0 ? isSlotEncoderFull(0) : false
        let full1 = want1 ? isSlotEncoderFull(1) : false
        let anyWant = want0 || want1
        let allWantingFull = anyWant && (!want0 || full0) && (!want1 || full1)
        let bypassFirstPaint0 = isFirstColdSync(0, want: want0, forceSync: sync0)
        let bypassFirstPaint1 = isFirstColdSync(1, want: want1, forceSync: sync1)
        let initialBacklog = (bypassFirstPaint0 || bypassFirstPaint1)
            ? max(0, backlog - lastLossyFirstPaintBytes)
            : backlog
        let initialGate = videoRate.frameGate(backlogBytes: initialBacklog, pendingBytes: pendingVideoBytes)
        let pureLosslessSettle = losslessSettle0 && !want1

        if initialGate == .backlog {
            if want0 && !losslessSettle0 { stats.videoBacklogSkips += 1 }
            if want1 { stats.videoBacklogSkips += 1 }
            if !pureLosslessSettle {
                noteLimited(nowUS: tickNowUS)
                notePressure(bandwidth: true, cpu: allWantingFull)
                evaluateQualityPressure()
            }
            return (false, false)
        }

        // Queueing, not distance: a 250 ms path with an empty queue is not
        // pressure. Transports without an RTT view fall back to PING SRTT.
        if !pureLosslessSettle {
            let queued = videoNetworkQueueUS.map { $0 > Self.videoQualityQueueUS } ?? (srttUS > Self.videoQualitySrttUS)
            notePressure(bandwidth: queued, cpu: allWantingFull)
            evaluateQualityPressure()
        }

        var sent0 = false
        var sent1 = false
        if want0 {
            let slotBacklog = bypassFirstPaint0 ? max(0, backlog - lastLossyFirstPaintBytes) : backlog
            sent0 = submitSlotFrame(slotIndex: 0, forceSync: sync0, isRefresh: refresh0, isStaticHeal: staticHeal0,
                                    isLosslessSettle: losslessSettle0,
                                    backlog: slotBacklog, encoderFull: full0)
        }
        if want1 {
            let slotBacklog = bypassFirstPaint1 ? max(0, backlog - lastLossyFirstPaintBytes) : backlog
            sent1 = submitSlotFrame(slotIndex: 1, forceSync: sync1, isRefresh: refresh1, isStaticHeal: staticHeal1,
                                    backlog: slotBacklog, encoderFull: full1)
        }
        return (sent0, sent1)
    }

    private func submitSlotFrame(slotIndex s: Int, forceSync: Bool, isRefresh: Bool = false,
                                 isStaticHeal: Bool = false, isLosslessSettle: Bool = false,
                                 backlog: Int, encoderFull: Bool) -> Bool {
        guard let encoder = regionSlots[s].encoder, let pixels = regionPixels else { return false }
        let submitNowUS = max(lastEncodeNowUS, latestEngineNowUS)
        if !forceSync, isUltraThinVideoRegime, regionSlots[s].lastSubmitUS != 0,
           Self.elapsedUS(submitNowUS, since: regionSlots[s].lastSubmitUS) < Self.ultraThinFrameIntervalUS {
            if !isLosslessSettle { stats.videoPacingSkips += 1 }
            return false
        }
        guard !encoderFull else {
            if !isLosslessSettle { stats.videoEncoderFullSkips += 1 }
            return false
        }
        let gate = videoRate.frameGate(backlogBytes: backlog, pendingBytes: pendingVideoBytes)
        guard gate == .allow else {
            if !isLosslessSettle {
                if gate == .backlog {
                    stats.videoBacklogSkips += 1
                } else {
                    // Self-imposed pacing (token bucket or estimated in-flight encoder
                    // bytes): the transport itself isn't backlogged, so do not mark
                    // `hostLimited` or charge false bandwidth pressure.
                    stats.videoPacingSkips += 1
                }
            }
            return false
        }
        var armedLosslessSettle = false
        var losslessBudget = 0
        if isLosslessSettle && !forceSync {
            losslessBudget = progressiveLosslessSettleSliceBudget(slotIndex: s)
            armedLosslessSettle = encoder.armProgressiveLosslessSettle(maxWakeSuperblocks32: losslessBudget)
            if !armedLosslessSettle {
                return false
            }
        }
        let submitSlot = (regionSlots[s].submitHead + regionSlots[s].framesPending) % Self.videoPendingFramesCap
        regionSlots[s].submitUS[submitSlot] = clock?() ?? 0
        let slotPixelsUS = regionSlots[s].lastPixelsCaptureUS > 0
            ? regionSlots[s].lastPixelsCaptureUS
            : regionPixelsCaptureUS
        regionSlots[s].submitCaptureUS[submitSlot] = isStaticHeal
            ? submitNowUS
            : (slotPixelsUS > 0 ? slotPixelsUS : currentCaptureUS)
        regionSlots[s].submitSync[submitSlot] = forceSync
        regionSlots[s].submitIsLosslessSettle[submitSlot] = armedLosslessSettle
        if armedLosslessSettle {
            regionSlots[s].lastLosslessSettleSubmitUS = max(submitNowUS, 1)
            regionSlots[s].lastLosslessSettleSB32Budget = losslessBudget
        } else {
            if isStaticHeal && !forceSync { regionSlots[s].lastRefineSubmitUS = max(submitNowUS, 1) }
            regionSlots[s].overlayExact = false
        }
        if forceSync { regionSlots[s].pendingSyncs += 1 }
        if regionSlots[s].framesPending == 0 { regionSlots[s].pendingSinceUS = max(submitNowUS, 1) }
        regionSlots[s].framesPending += 1
        regionSlots[s].lastSubmitUS = max(submitNowUS, 1)
        regionSlots[s].unsubmittedChanges = false
        regionSlots[s].unsubmittedSinceUS = 0
        if stats.videoFramesSent == 0 && firstVideoSubmitUS == 0 {
            firstVideoSubmitUS = clock?() ?? lastEncodeNowUS
        }
        let answersRequest = forceSync && regionSlots[s].syncRequestPending
        if handoffActive {
            if answersRequest { reclaimShownTiles(slotIndex: s) }
            takePendingClaims(slotIndex: s)
        }
        let r = regionSlots[s].pixelRect
        let sliceBytes = r.w * r.h * 4
        let slicePtr = UnsafeRawBufferPointer(start: pixels.baseAddress!.advanced(by: regionSlots[s].pixelByteOffset),
                                              count: sliceBytes)
        let changedOff = regionSlots[s].changedOffset
        let changedCount = regionSlots[s].changedCount
        let changed: UnsafeBufferPointer<UInt8>? = regionSlots[s].changesKnown
            ? regionChanged.map { UnsafeBufferPointer(start: $0.baseAddress!.advanced(by: changedOff), count: changedCount) }
            : nil
        if forceSync || armedLosslessSettle || !regionSlots[s].changesKnown {
            regionSlots[s].submitChangedFraction[submitSlot] = 1.0
        } else if let changed, changedCount > 0 {
            var codedSB = 0
            for i in 0..<changedCount where changed[i] != 0 { codedSB &+= 1 }
            regionSlots[s].submitChangedFraction[submitSlot] = Double(codedSB) / Double(changedCount)
        } else {
            regionSlots[s].submitChangedFraction[submitSlot] = 1.0
        }
        if forceSync && isRefresh && !answersRequest {
            encoder.noteRefreshSync()
        }
        encoder.encode(bgra: slicePtr, forceSync: forceSync, timeUS: submitNowUS, changed: changed)
        // (what changes in this slot from here on is since this frame)
        if let map = regionChanged {
            map.baseAddress!.advanced(by: changedOff).initialize(repeating: 0, count: changedCount)
            regionSlots[s].changesKnown = true
        }
        if forceSync {
            // A keyframe re-codes everything in this slot at today's budget.
            regionSlots[s].refreshDamagePixels = 0
            regionSlots[s].lastRegionSyncUS = max(submitNowUS, 1)
            regionSlots[s].capAtLastSync = effectiveBitrateCap(for: s) ?? Int.max
        }
        if answersRequest {
            // Any sync frame answers the request (a re-sharpen included);
            // the next answer waits out the minimum interval from this one.
            regionSlots[s].syncRequestPending = false
            regionSlots[s].lastRequestedSyncUS = max(submitNowUS, 1)
            stats.videoSyncRequestSyncs += 1
        }
        return true
    }

    static let videoQualitySrttUS: UInt64 = 45_000 // SRTT above this = video queuing (no transport RTT)
    static let videoQualityQueueUS: UInt64 = 45_000 // standing network queue above this = pressure

    /// Standing queue in the network: transport smoothed − minimum RTT.
    var videoSmoothedQueueUS: UInt64? {
        transport.transportRTT.map { $0.smoothedUS > $0.minUS ? $0.smoothedUS - $0.minUS : 0 }
    }

    /// The latest PING's round trip over the best one (nil without a PONG in
    /// the last 2 s). A smoothed RTT only moves when ACKs come back: once
    /// video is cut to its floor there are few, and a second of queue reads
    /// as present for ~20 s after it drained. The PING, once a second, is
    /// fresh — but one reading, which can land between bursts.
    var videoPingQueueUS: UInt64? {
        let refNowUS = max(lastEncodeNowUS, latestEngineNowUS)
        guard pingRTTAtUS != 0,
              refNowUS >= pingRTTAtUS,
              refNowUS - pingRTTAtUS < 2_000_000 else { return nil }
        return pingRTTLatestUS > pingRTTMinUS ? (pingRTTLatestUS - pingRTTMinUS) : 0
    }

    /// The smaller of the two: is a queue standing now?
    public var videoNetworkQueueUS: UInt64? {
        guard let smoothed = videoSmoothedQueueUS else { return nil }
        guard freshQueueSignal, let ping = videoPingQueueUS else { return smoothed }
        return min(smoothed, ping)
    }

    func notePressure(bandwidth: Bool, cpu: Bool) {
        if qualityWindowAttempts == 0 { qualityWindowStartUS = lastEncodeNowUS }
        qualityWindowAttempts += 1
        if bandwidth && !cpu { qualityWindowPressure += 1 } // network, not CPU
    }

    /// Bandwidth-driven quality ladder. A window with sustained network
    /// pressure lowers quality one step; sustained health recovers a step.
    func evaluateQualityPressure() {
        guard qualityWindowAttempts >= Self.videoQualityWindow else { return }
        // Keep enough samples on a slow link, but never climb or cut
        // twice as fast just because the display is running at 120 Hz.
        if highRefreshNegotiated,
           Self.elapsedUS(lastEncodeNowUS, since: qualityWindowStartUS) < Self.videoQualityWindowUS { return }
        let pressured = qualityWindowPressure * 3 >= qualityWindowAttempts // ≥ 1/3 of the window
        qualityWindowAttempts = 0
        qualityWindowPressure = 0
        let before = effectiveQualityLevel
        updateSharpCeiling(pressured: pressured)
        if pressured {
            qualityHealthyStreak = 0
            // preferSharpness: don't degrade quality on bandwidth pressure —
            // let the backlog governor drop framerate (frames skip newest-wins)
            // while quality stays high.
            if !policyPreferSharpness && qualityLevel < Self.maxQualityLevel {
                qualityLevel += 1
            }
        } else {
            qualityHealthyStreak += 1
            if qualityHealthyStreak >= Self.videoQualityHealthyWindows && qualityLevel > 0 {
                qualityHealthyStreak = 0
                qualityLevel -= 1
            }
        }
        let after = effectiveQualityLevel
        if after != before {
            forEachActiveEncoder { $0.setQualityLevel(after) }
            if after > before { stats.qualityDowngrades += 1 } else { stats.qualityUpgrades += 1 }
        }
    }

    /// Prefer sharpness (§4.6): the sharper frame-QP ceiling goes on after
    /// `sharpHealthyNeeded` pressure-free windows in a row and comes off at
    /// the first pressured one. Each fall-back doubles the healthy run the
    /// next try needs (up to `sharpHealthyWindowsMax`), so a link that
    /// can't carry it settles at the default instead of flapping.
    func updateSharpCeiling(pressured: Bool) {
        guard policyPreferSharpness else { return }
        if pressured {
            sharpHealthyStreak = 0
            guard sharpCeiling else { return }
            sharpCeiling = false
            sharpHealthyNeeded = min(sharpHealthyNeeded * 2, Self.sharpHealthyWindowsMax)
            stats.sharpCeilingOff += 1
            forEachActiveEncoder { $0.setMaxFrameQP(nil) }
        } else {
            sharpHealthyStreak += 1
            guard !sharpCeiling, sharpHealthyStreak >= sharpHealthyNeeded else { return }
            sharpCeiling = true
            stats.sharpCeilingOn += 1
            forEachActiveEncoder { $0.setMaxFrameQP(Self.sharpMaxFrameQP) }
        }
    }

    /// The frame-QP ceiling the viewer's preference puts in force; nil = the
    /// encoder's default. HEVC that `followContentCodec` chose has the looser one on any link: its
    /// default held dense motion over the target rate (BENCHMARKS "Codec by content").
    var regionMaxFrameQP: Int? {
        sharpCeiling ? Self.sharpMaxFrameQP
            : contentCodec.onHEVC ? ContentCodecPolicy.maxFrameQP
            : smoothFloor ? Self.smoothMaxFrameQP : nil
    }

    /// Prefer smooth motion (§4.6): the looser ceiling while the link has no
    /// room, the default once it has. Follows `linkRoom`, a property of the
    /// link, so the looser frames can't switch it off themselves. The live
    /// encoder also gets its own trade (`setSmoothMotion`: AV1's looser
    /// quantizer and higher aim).
    func updateSmoothFloor() {
        let want = policyPreferSmoothness && !linkRoom.hasRoom
        guard want != smoothFloor else { return }
        smoothFloor = want
        if want { stats.smoothFloorOn += 1 } else { stats.smoothFloorOff += 1 }
        let qp = regionMaxFrameQP
        forEachActiveEncoder {
            $0.setMaxFrameQP(qp)
            $0.setSmoothMotion(want)
        }
    }

    /// Effective level fed to the encoder: at least the presented-scale floor,
    /// at most the client's quality-floor cap.
    var effectiveQualityLevel: Int {
        min(max(qualityLevel, policyScaleLevel), policyMaxLevel)
    }

    /// Apply a client QUALITY policy (§3.5 TLV): presented scale, quality
    /// floor, sharpness-vs-smoothness — bounds on the automatic loop.
    func applyQualityPolicy(scalePct: Int, floor: UInt8, preferSharpness: Bool, preferSmoothness: Bool = false) {
        clientQuality = (scalePct, floor, preferSharpness, preferSmoothness)
        policyScaleLevel = scalePct == 0 ? 0
            : scalePct >= 88 ? 0 : scalePct >= 62 ? 1 : scalePct >= 38 ? 2 : 3
        // QualityFloor n (1–3) caps the loop at level n; automatic doesn't.
        policyMaxLevel = floor == QualityFloor.automatic ? Self.maxQualityLevel
            : min(Self.maxQualityLevel, Int(floor))
        policyPreferSharpness = preferSharpness
        if !preferSharpness && sharpCeiling {
            sharpCeiling = false
            forEachActiveEncoder { $0.setMaxFrameQP(nil) }
        }
        if !preferSharpness { sharpHealthyStreak = 0; sharpHealthyNeeded = Self.sharpHealthyWindowsMin }
        policyPreferSmoothness = preferSmoothness && !preferSharpness
        updateSmoothFloor()
        let eff = effectiveQualityLevel
        forEachActiveEncoder {
            $0.setPreferSharpness(preferSharpness)
            $0.setQualityLevel(eff)
        }
    }

    /// Encoder output, on the engine queue (see VideoRegionEncoder contract).
    /// The generation guard drops async stragglers from a dissolved session.
    func videoEncoderDelivered(slotIndex s: Int, generation: UInt32, data: [UInt8], sync: Bool, config: [UInt8]?) {
        guard regionActive, s < regionActiveCount,
              regionSlots[s].active, generation == regionSlots[s].generation else { return }
        var deliveredCaptureUS = currentCaptureUS
        var wasLosslessSettle = false
        var deliveredChangedFrac = 1.0
        if regionSlots[s].framesPending > 0 {
            let head = regionSlots[s].submitHead
            wasLosslessSettle = regionSlots[s].submitIsLosslessSettle[head]
            regionSlots[s].submitIsLosslessSettle[head] = false
            deliveredChangedFrac = regionSlots[s].submitChangedFraction[head]
            regionSlots[s].submitChangedFraction[head] = 1.0
            if regionSlots[s].submitCaptureUS[head] > 0 {
                deliveredCaptureUS = regionSlots[s].submitCaptureUS[head]
            }
            if regionSlots[s].submitSync[head] && regionSlots[s].pendingSyncs > 0 {
                regionSlots[s].pendingSyncs -= 1
            }
            regionSlots[s].framesPending -= 1
            if let clock {
                stats.videoEncodeUSSum &+= clock() &- regionSlots[s].submitUS[head]
                stats.videoEncodeCount += 1
            }
            regionSlots[s].submitHead = (head + 1) % Self.videoPendingFramesCap
            regionSlots[s].pendingSinceUS = regionSlots[s].framesPending == 0 ? 0 : max(lastEncodeNowUS, 1)
        }
        // This delivery's claims (one entry per submit, in order).
        let claimed: ContiguousArray<Int32>? = handoffActive && !regionSlots[s].claimsInFlight.isEmpty
            ? regionSlots[s].claimsInFlight.removeFirst() : nil
        // An empty delivery is a failed or dropped encode (the contract's
        // one-delivery-per-submit pacing). Never put it on the wire; a
        // sustained run means the encoder is broken (e.g. a VT session
        // invalidated by sleep/wake) — dissolve (lossless repaint) and let a
        // fresh encoder re-form it.
        guard !data.isEmpty else {
            if let claimed { returnClaims(claimed, slotIndex: s) }
            noteEmptyDelivery(slotIndex: s)
            return
        }
        // A generation's first frame claims every tile of this slot; later ones, what changed.
        let claimAll = !regionSlots[s].startSent
        if !regionSlots[s].startSent {
            guard let config, let encoder = regionSlots[s].encoder else {
                if let claimed { returnClaims(claimed, slotIndex: s) }
                noteEmptyDelivery(slotIndex: s)
                return
            }
            let r = regionSlots[s].pixelRect
            guard sendVideoMessage(.start(region: regionSlots[s].id, generation: regionSlots[s].generation,
                                          x: UInt16(r.x), y: UInt16(r.y),
                                          width: UInt16(r.w), height: UInt16(r.h),
                                          codec: encoder.codecID, config: config)) else {
                dissolveRegion()
                return
            }
            regionSlots[s].startSent = true
            regionSlots[s].shownGeneration = nil // (the START replaced it on the Viewer)
            if regionSlots[s].unsubmittedChanges {
                let deliveredNowUS = max(max(lastEncodeNowUS, latestEngineNowUS), 1)
                regionSlots[s].unsubmittedSinceUS = max(regionSlots[s].unsubmittedSinceUS, deliveredNowUS)
            }
            if (0..<regionActiveCount).allSatisfy({ regionSlots[$0].startSent }) {
                lastLossyFirstPaintBytes = 0
            }
        }
        regionSlots[s].emptyDeliveries = 0
        // The LWW stamp: any record sent from now on carries a seq ≥ this, so
        // a dissolve repaint (strictly later tick → strictly newer seq) beats
        // this frame at the viewer even if the channels cross in flight.
        let stamp = nextFrameSeq
        regionSlots[s].frameSeq = stamp
        var claims = VideoClaims.all
        if handoffActive {
            let (c0, r0, c1, r1) = regionSlots[s].tileBox
            if claimAll {
                for row in r0...r1 {
                    for col in c0...c1 { claimTile(row * grid.cols + col, stamp: stamp) }
                }
            } else if let claimed {
                claims = .runs(claimRuns(claimed, slotIndex: s))
                for t in claimed { claimTile(Int(t), stamp: stamp) }
            } else {
                claims = .runs([])
            }
        }
        if let claimed { recycleClaims(claimed, slotIndex: s) }
        guard sendVideoMessage(.frame(region: regionSlots[s].id, generation: regionSlots[s].generation,
                                      seq: stamp, sync: sync,
                                      captureUS: deliveredCaptureUS, claims: claims, data: data)) else {
            // A frame too big for the wire can't be skipped either: every
            // later frame predicts from it. Fall back to lossless tiles.
            dissolveRegion()
            return
        }
        stats.videoFramesSent += 1
        if wasLosslessSettle {
            stats.gscLosslessSettleFrames += 1
            let budget = regionSlots[s].lastLosslessSettleSB32Budget
            if budget > 0, regionSlots[s].encoder?.needsLosslessSettle == true {
                let sample = max(96, min(2048, data.count / max(1, budget)))
                regionSlots[s].estimatedLosslessBytesPerSB32 =
                    (regionSlots[s].estimatedLosslessBytesPerSB32 * 3 + sample) / 4
            }
        }
        if let encoder = regionSlots[s].encoder,
           encoder.supportsInStreamLosslessSettle,
           !encoder.needsLosslessSettle,
           regionSlots[s].framesPending == 0,
           !regionSlots[s].unsubmittedChanges,
           !regionSlots[s].syncRequestPending {
            noteSlotSettledLosslessly(slotIndex: s)
            settleLeftMuchUS = 0
        } else if let encoder = regionSlots[s].encoder,
                  regionSlots[s].lastLosslessSettleSubmitUS > regionSlots[s].lastAnyChangeUS,
                  encoder.remainingInexactSuperblocks32
                    > Self.smoothSettleSoonSlices * progressiveLosslessSettleSliceBudget(slotIndex: s) {
            settleLeftMuchUS = regionSlots[s].lastLosslessSettleSubmitUS
        }
        let frameSize = Double(data.count)
        if sync {
            regionSlots[s].syncBytesEWMA = regionSlots[s].syncBytesEWMA == 0
                ? frameSize : regionSlots[s].syncBytesEWMA * 0.75 + frameSize * 0.25
        } else if !wasLosslessSettle {
            // Require two consecutive large inter frames before fast-attacking upward (`0.5`),
            // clamping isolated 1-frame disocclusion spikes to `1.35×` and tracking changed area
            // so a single window open/close does not inflate `pendingVideoBytes` and throttle
            // subsequent window-drag or partial-UI frames via `vpace`.
            let prevEWMA = regionSlots[s].frameBytesEWMA
            let prevSample = regionSlots[s].lastInterFrameBytes
            regionSlots[s].lastInterFrameBytes = frameSize
            if prevEWMA == 0 {
                if let capBps = effectiveBitrateCap(for: s), capBps > 0 {
                    let twoFrameShares = Double(capBps) / (8.0 * 15.0)
                    regionSlots[s].frameBytesEWMA = min(frameSize, max(twoFrameShares, frameSize * 0.35))
                } else {
                    regionSlots[s].frameBytesEWMA = frameSize
                }
                regionSlots[s].frameChangedFracEWMA = max(0.05, deliveredChangedFrac)
            } else {
                let sustainedSpike = frameSize > prevEWMA && prevSample > prevEWMA * 1.35
                let dampedSample = (frameSize > prevEWMA && !sustainedSpike)
                    ? min(frameSize, prevEWMA * 1.35)
                    : frameSize
                let alpha = dampedSample > prevEWMA ? (sustainedSpike ? 0.5 : 0.25) : 0.35
                regionSlots[s].frameBytesEWMA = prevEWMA * (1 - alpha) + dampedSample * alpha
                let fracAlpha = deliveredChangedFrac >= regionSlots[s].frameChangedFracEWMA ? 0.25 : 0.35
                regionSlots[s].frameChangedFracEWMA = max(
                    0.05,
                    regionSlots[s].frameChangedFracEWMA * (1 - fracAlpha) + deliveredChangedFrac * fracAlpha
                )
            }
        }
        noteUpdateSent(nowUS: clock?() ?? lastEncodeNowUS)
        if sync { stats.videoSyncBytesSent += data.count }
        if claimAll && sync && regionActiveCount == 1 && videoInitialSyncBytes == 0 {
            videoInitialSyncBytes = data.count
            videoInitialSyncSentUS = max(max(lastEncodeNowUS, latestEngineNowUS), 1)
        }
        if stats.videoFramesSent == 1, let onFirstVideoFrame {
            let now = clock?() ?? lastEncodeNowUS
            onFirstVideoFrame(data.count, sync, now > firstVideoSubmitUS ? now - firstVideoSubmitUS : 0)
        }
        if s == 0,
           regionSlots[0].codec == VideoCodec.gsc4,
           regionSlots[0].encoder?.isComputeOverloaded == true {
            stepDownOverloadedGSC4(nowUS: max(lastEncodeNowUS, latestEngineNowUS))
        } else if s < regionActiveCount,
                  regionSlots[s].codec == VideoCodec.av1,
                  regionSlots[s].encoder?.isComputeOverloaded == true {
            stepDownOverloadedAV1(nowUS: max(lastEncodeNowUS, latestEngineNowUS))
        }
    }

    /// The negotiated codecs this link allows, in preference order.
    /// - `GSC4` (`VideoCodec.gsc4`, 8-bit 4:4:4) runs regardless of `linkRoom`: constrained
    ///   `< 6 Mbit/s` links clamp transform chroma to `4:2:0` (`Sub420`, plus `< 1.5 Mbit/s`
    ///   LF-only chroma and `< 350 kbit/s` / Rung 1 compact sync frames) while keeping UI
    ///   `B8_PALETTE` / `B8_IBC` blocks in full `4:4:4`, so `GSC4` starts immediately on LAN and
    ///   thin WAN links alike. Excluded for the current grid only if `GSC4` refused `start`
    ///   (`gsc4UnavailableForCurrentGrid`).
    /// - Glass Act's AV1 (`videoAV1FromGlassAct`) runs regardless of `linkRoom`: with
    ///   complexity-predicted key frames it beats HEVC down to 2 Mbit/s as well as on fast
    ///   links, and starts on AV1 immediately (never waiting for HEVC to deliver 6 Mbit/s).
    /// - Legacy libaom AV1 runs only while `linkRoom` says there's room, or when the viewer
    ///   prefers smooth motion. On a thin link libaom at its default ceiling loses frames
    ///   to HEVC, whereas under smooth motion's ceiling and aim it beats HEVC (BENCHMARKS
    ///   "AV1 at ceiling 60: a higher rate aim").
    /// Never empty while any is negotiated. A loss of room waits for the next region; a gain
    /// (or Glass Act's kernels finishing compilation) moves the live region up (`upgradeRegionCodec`).
    var allowedVideoCodecs: [UInt8] {
        // `negotiatedVideoCodecs` already excludes GSC4 in 10-bit mode and AV1 in 10-bit mode
        // unless Glass Act's hybrid encoder and `color10Bit` + (`videoAV1`|`videoAV1GlassAct`) were negotiated.
        var pool = negotiatedVideoCodecs
        if gsc4UnavailableForCurrentGrid {
            let withoutGSC4 = pool.filter { $0 != VideoCodec.gsc4 }
            if !withoutGSC4.isEmpty { pool = withoutGSC4 }
        }
        if av1UnavailableForCurrentGrid {
            let withoutAV1 = pool.filter { $0 != VideoCodec.av1 }
            if !withoutAV1.isEmpty { pool = withoutAV1 }
        }
        if contentCodec.onHEVC || prefersHardwareHEVCForBaseApple7, pool.contains(VideoCodec.hevc) {
            pool.removeAll { $0 == VideoCodec.hevc }
            pool.insert(VideoCodec.hevc, at: 0)
            return pool
        }
        guard !videoAV1FromGlassAct && !linkRoom.hasRoom && !policyPreferSmoothness else { return pool }
        let others = pool.filter { !LinkRoomPolicy.governs($0) }
        return others.isEmpty ? pool : others
    }

    /// A successful delivery, a new stream or resuming after a pause
    /// restarts this window. Use engine time, also on simulated links.
    func noteEmptyDelivery(slotIndex s: Int) {
        if regionSlots[s].emptyDeliveries == 0 { regionSlots[s].emptySinceUS = lastEncodeNowUS }
        regionSlots[s].emptyDeliveries += 1
        let expired = highRefreshNegotiated
            ? Self.elapsedUS(lastEncodeNowUS, since: regionSlots[s].emptySinceUS) >= Self.videoEmptyLimitUS
            : regionSlots[s].emptyDeliveries >= Self.videoMaxEmptyDeliveries
        if expired {
            stats.videoEncoderFailures += 1
            dissolveRegion()
        }
    }

    /// A frame in the encoder longer than this means the encoder stopped
    /// answering (a hardware encode takes ~15 ms; libaom at 5K under 50).
    static let videoEncoderStallUS: UInt64 = 3_000_000

    /// An encoder stopped answering: give its codec up for this session.
    /// Regions form on the next negotiated codec (in tandem, giving up the
    /// stalled codec automatically falls back to single-region on the survivor);
    /// with none left, lossless tiles carry the screen.
    func checkEncoderStall(nowUS: UInt64) {
        guard regionActive else { return }
        for s in 0..<regionActiveCount {
            guard regionSlots[s].framesPending > 0, regionSlots[s].pendingSinceUS != 0,
                  nowUS &- regionSlots[s].pendingSinceUS > Self.videoEncoderStallUS else { continue }
            let codec = regionSlots[s].codec
            if !stalledVideoCodecs.contains(codec) { stalledVideoCodecs.append(codec) }
            negotiatedVideoCodecs.removeAll { $0 == codec }
            videoStalled = negotiatedVideoCodecs.isEmpty
            stats.videoEncoderStalls += 1
            onVideoEncoderStalled?(codec, !videoStalled)
            dissolveRegion(revealUnchanged: false, nowUS: nowUS)
            return
        }
    }

    /// `revealUnchanged: false` repaints the whole region — for a lost video
    /// stream, where the STOP carrying the reveal bitmap may never arrive
    /// and only newer records are sure to clear the overlay.
    func dissolveRegion(revealUnchanged: Bool = true, sendStop: Bool = true, nowUS: UInt64? = nil) {
        guard regionActive else { return }
        contentCodec = ContentCodecPolicy()
        let overall = regionPixelRect
        let activeCount = regionActiveCount
        var totalRevealed = 0

        for s in 0..<activeCount {
            let (c0, r0, c1, r1) = regionSlots[s].tileBox
            // The generation the Viewer shows for this slot: this one once its
            // START went, else, right after an upgrade, the one before
            // (`shownGeneration`); none before a slot's first START.
            let shown = regionSlots[s].startSent ? regionSlots[s].generation : regionSlots[s].shownGeneration
            regionSlots[s].shownGeneration = nil
            let reveal = revealUnchanged && shown != nil && regionPixels != nil
            var revealBits = reveal ? [UInt8](repeating: 0, count: (grid.count + 7) / 8) : []

            var scoredPerceptual = false
            let slotRect = regionSlots[s].pixelRect
            let sbCols = (slotRect.w + 63) / 64
            let sbRows = (slotRect.h + 63) / 64
            let sbCount = sbCols * sbRows
            if perceptualSettleEnabled,
               reveal,
               sendStop,
               regionSlots[s].startSent,
               regionSlots[s].codec == VideoCodec.gsc4,
               regionSlots[s].framesPending == 0,
               !regionSlots[s].syncRequestPending,
               sbCount > 0,
               sbCount <= perceptualTileScores.count,
               let encoder = regionSlots[s].encoder,
               let pixels = regionPixels {
                let byteOff = regionSlots[s].pixelByteOffset
                if byteOff >= 0, byteOff < pixels.count {
                    let slice = UnsafeRawBufferPointer(
                        start: pixels.baseAddress!.advanced(by: byteOff),
                        count: pixels.count - byteOff
                    )
                    scoredPerceptual = perceptualTileScores.withUnsafeMutableBufferPointer { scoresBuf in
                        let sub = UnsafeMutableBufferPointer(start: scoresBuf.baseAddress, count: sbCount)
                        return encoder.scorePerceptualTiles(bgra: slice, bytesPerRow: overall.w * 4, into: sub)
                    }
                }
            }
            if scoredPerceptual {
                stats.perceptualSettlesScored += 1
            }

            var syncedObservedHashes = false
            if let shown, sendStop {
                if reveal, let pixels = regionPixels {
                    for row in r0...r1 {
                        for col in c0...c1 {
                            let idx = row * grid.cols + col
                            let t = ledger[idx]
                            let (x, y, tw, th) = grid.rect(of: idx)
                            let h = XXH64.hashRows(frame: UnsafeRawBufferPointer(pixels),
                                                   bytesPerRow: overall.w * 4,
                                                   x: x - overall.x, y: y - overall.y, tw: tw, th: th)
                            lastObservedHash[idx] = h
                            if t.ackedHash != 0 && t.inflightSeq == 0 && h == t.ackedHash {
                                revealBits[idx >> 3] |= 1 << UInt8(idx & 7)
                                totalRevealed += 1
                            }
                        }
                    }
                    syncedObservedHashes = true
                }
                sendVideoMessage(.stop(region: regionSlots[s].id, generation: shown, reveal: revealBits))
            }
            if !syncedObservedHashes, let pixels = regionPixels {
                for row in r0...r1 {
                    for col in c0...c1 {
                        let idx = row * grid.cols + col
                        let (x, y, tw, th) = grid.rect(of: idx)
                        lastObservedHash[idx] = XXH64.hashRows(
                            frame: UnsafeRawBufferPointer(pixels),
                            bytesPerRow: overall.w * 4,
                            x: x - overall.x,
                            y: y - overall.y,
                            tw: tw,
                            th: th
                        )
                    }
                }
            }
            regionSlots[s].encoder?.stop()
            regionSlots[s].encoder = nil
            regionSlots[s].active = false
            regionSlots[s].framesPending = 0
            regionSlots[s].pendingSyncs = 0
            regionSlots[s].pendingSinceUS = 0
            regionSlots[s].lastSubmitUS = 0
            regionSlots[s].lastLosslessSettleSubmitUS = 0
            regionSlots[s].lastRefineSubmitUS = 0
            regionSlots[s].lastLosslessSettleSB32Budget = 0
            regionSlots[s].overlayExact = false
            regionSlots[s].unsubmittedChanges = false
            regionSlots[s].unsubmittedSinceUS = 0
            regionSlots[s].syncRequestPending = false
            resetClaimsInFlight(slotIndex: s)
            for t in regionSlots[s].claimPendingTiles { claimPending[Int(t)] = false }
            regionSlots[s].claimPendingTiles.removeAll(keepingCapacity: true)

            for row in r0...r1 {
                for col in c0...c1 {
                    let idx = row * grid.cols + col
                    let viewerShowsLastVideoFrame = !handoffActive || videoShown[idx]
                    inRegion[idx] = false
                    videoShown[idx] = false
                    handoffDue[idx] = false
                    if reveal {
                        if revealBits[idx >> 3] & (1 << UInt8(idx & 7)) == 0 {
                            // Changed under the video. A pre-formation send
                            // still in flight carries an older seq than the
                            // video and can't clear the overlay: go cold for a
                            // fresh absolute send. Otherwise keep the ACKed
                            // base (the canvas holds it exactly — DELTA-able)
                            // and just volunteer the tile.
                            if ledger[idx].inflightSeq != 0 {
                                ledger.clearInflight(idx)
                                ledger.markCold(idx)
                                if scoredPerceptual {
                                    stats.perceptualTier1TilesScheduled += 1
                                }
                            } else if scoredPerceptual && viewerShowsLastVideoFrame {
                                let sbIdx = (row - r0) * sbCols + (col - c0)
                                let score = sbIdx >= 0 && sbIdx < sbCount
                                    ? perceptualTileScores[sbIdx]
                                    : UInt16.max
                                let prio = TileLedger.repaintPriority(forPerceptualScore: score)
                                ledger.scheduleRepaint(idx, priority: prio)
                                if prio >= TileLedger.priorityTier1Mild {
                                    stats.perceptualTier1TilesScheduled += 1
                                } else {
                                    stats.perceptualTier2TilesScheduled += 1
                                    if prio == TileLedger.priorityOverlayExact {
                                        stats.perceptualOverlayExactTilesScheduled += 1
                                    }
                                }
                            } else {
                                ledger.scheduleRepaint(idx)
                                if scoredPerceptual {
                                    stats.perceptualTier1TilesScheduled += 1
                                }
                            }
                        }
                        continue
                    }
                    // Cold state: forces the lossless repaint (and marks the tile
                    // scroll-unsafe until re-ACKed). The pending-repaint mask
                    // volunteers it even on a static screen.
                    ledger.forget(idx)
                    ledger.scheduleRepaint(idx)
                }
            }
        }

        stats.overlayTilesRevealed += totalRevealed
        let dissolveNowUS = nowUS ?? clock?() ?? lastEncodeNowUS
        if openBatchCount == 0 && ackDelayUS > 0 {
            ackDelayUS = min(ackDelayUS, max(srttUS, governor.minPathUS &+ governor.queueDelayUS))
        }
        if ledger.pendingRepaintCount > 0 {
            let floor = postDissolveLinkFloorBytesPerSecond(nowUS: dissolveNowUS) ?? 0
            if let ceiling = postDissolveLinkCeilingBytesPerSecond(nowUS: dissolveNowUS) {
                governor.capForPostDissolve(linkBytesPerSecond: ceiling,
                                            floorBytesPerSecond: floor,
                                            burstUS: Self.owedBurstUS,
                                            limit: rateLimit,
                                            nowUS: dissolveNowUS)
            } else {
                if floor > 0 {
                    let measuredCap = linkCapacityBytesPerSecond
                    let provenSubCrisp = (measuredCap > 0 && measuredCap < CrispMotionGate.minLinkBytesPerSecond)
                        || (videoRate.rate > 0 && videoRate.rate < CrispMotionGate.minLinkBytesPerSecond)
                    governor.restoreForPostDissolve(floorBytesPerSecond: floor,
                                                    burstUS: Self.owedBurstUS,
                                                    preserveSlowStart: !provenSubCrisp,
                                                    limit: rateLimit,
                                                    nowUS: dissolveNowUS)
                }
                if ledger.pendingRepaintCount >= Self.pinnedFormMinTiles {
                    governor.prepareForPostDissolveRepaint()
                }
            }
        }
        regionActiveCount = 0
        regionFormedAtUS = 0
        lastLossyFirstPaintBytes = 0
        regionInitialSyncDrained = false
        videoInitialSyncBytes = 0
        videoInitialSyncSentUS = 0
        videoRate.noteRegionBoundary(dissolved: true)
        resetVideoFlightTracking()
        if videoRecoveryRung == 1 { videoRecoveryRung = 0 }
        updateVideoRateBounds()
        lastDissolveUS = dissolveNowUS
        if !regionFromColdStart {
            lastMotionDissolveTick = videoTickCounter
            lastMotionDissolveUS = lastDissolveUS
        }
        regionFromColdStart = false
        regionColdStartHeavyStreak = 0
        crispGate.reset()
        lastDissolveTick = videoTickCounter
        qualityLevel = 0
        qualityWindowAttempts = 0
        qualityWindowPressure = 0
        qualityHealthyStreak = 0
        traceDrag("region dissolve tick=\(videoTickCounter) quietLimit=\(regionQuietLimit) bytesOut=\(stats.bytesOut)")
        stats.videoRegionsDissolved += 1
        onVideoCodecChanged?(nil)
    }

    /// Best known link-rate ceiling (bytes/s) when dissolving a video region into
    /// lossless tile datagrams (`nil` on an uncongested fast LAN):
    /// 1. `LinkEstimate` queued capacity (`linkCapacityBytesPerSecond`), when measured.
    /// 2. Before `LinkEstimate` engages (`netq < 30 ms` throughout video streaming):
    ///    on WAN paths (`srttUS > 15 ms`), `max(vlink, link rx)` when `vlink > 0` or
    ///    `max(wanInitialFloor, link rx)` when `vlink == 0`; on low-RTT paths,
    ///    `max(vlink, link rx)` only when `vlink` backed off below the 20 Mbps 4:2:0 ceiling.
    func isVideoRecentlyLinkPressured(nowUS: UInt64) -> Bool {
        if transport.videoBacklogBytes > 0 { return true }
        if (videoNetworkQueueUS ?? 0) >= VideoRateController.queueLowUS { return true }
        let holdUS = max(5_000_000, effectiveRegionQuietUSLimit(nowUS: nowUS) &+ 2_000_000)
        return videoRate.wasRecentlyLinkPressured(nowUS: nowUS, withinUS: holdUS)
    }

    func postDissolveLinkCeilingBytesPerSecond(nowUS: UInt64) -> Int? {
        let linkCap = effectiveVideoLinkCapacity(nowUS: nowUS)
        if linkCap > 0 { return linkCap }
        let vlink = videoRate.rate
        let rx = linkEstimate.deliveredBytesPerSecond(nowUS: nowUS)
        if !isLowRTTLANPath && srttUS > Self.tandemColdStartMaxSrttUS {
            if vlink > 0 { return max(vlink, rx) }
            let wanInitialFloor = srttUS >= SendGovernor.highRTTUS
                ? max(SendGovernor.minAutoRate,
                      min(SendGovernor.initialAutoRate,
                          Int(UInt64(SendGovernor.initialWindowBytes) * 1_000_000 / srttUS)))
                : SendGovernor.initialAutoRate
            return max(wanInitialFloor, rx)
        }
        if vlink > 0,
           vlink < videoRate.maxRateBytesPerSecond,
           videoRate.linkMeasurements > 0,
           isVideoRecentlyLinkPressured(nowUS: nowUS) {
            return max(vlink, rx)
        }
        return nil
    }

    /// Proven clean link-rate floor (bytes/s) to restore a video-starved `SendGovernor`
    /// up to when a video region dissolves normally (`nil` on Rung 2 abort, recent
    /// datagram loss hold, or before any throughput reading exists).
    func postDissolveLinkFloorBytesPerSecond(nowUS: UInt64) -> Int? {
        guard videoRecoveryRung != 2, !governor.isInLossHold(nowUS: nowUS) else { return nil }
        let linkCap = linkCapacityBytesPerSecond
        let proven = linkCap > 0
            ? linkCap
            : max(videoRate.rate, linkEstimate.deliveredBytesPerSecond(nowUS: nowUS))
        guard proven > 0 else { return nil }
        return max(SendGovernor.minAutoRate, Int(Double(proven) * SendGovernor.drainFactor))
    }

    /// Proven concurrent video throughput (bytes/s) sharing the bottleneck within
    /// `SendGovernor.deliveryWindowUS` (`1.0 s`), so per-tile `handoff record`
    /// trickles sent alongside active video never mistake tile-only
    /// `limitedDeliveryRate` for the whole link's capacity.
    func concurrentVideoBytesPerSecond(nowUS: UInt64) -> Int {
        let videoActiveRecently = regionActive
            || transport.videoInFlightBytes > 0
            || transport.videoBacklogBytes > 0
            || (lastVideoSentUS != 0 && Self.elapsedUS(nowUS, since: lastVideoSentUS) <= SendGovernor.deliveryWindowUS)
        guard videoActiveRecently else { return 0 }
        let rx = linkEstimate.deliveredBytesPerSecond(nowUS: nowUS)
        let tileLastSec = governor.deliveredInLastSecond(nowUS: nowUS)
        let confirmedVideoRx = max(0, rx - tileLastSec)
        var measuredVideo = 0
        if videoRate.rate > 0 {
            let activeBytes = max(
                videoRate.recentOfferedBytesPerSecond(nowUS: nowUS),
                max(0, transport.videoInFlightBytes) + max(0, transport.videoBacklogBytes)
            )
            measuredVideo = min(videoRate.rate, activeBytes)
        }
        var concurrent = max(confirmedVideoRx, measuredVideo)
        let linkCap = linkCapacityBytesPerSecond
        if linkCap > 0 {
            let tileRecent = governor.limitedDeliveryRate(nowUS: nowUS) ?? tileLastSec
            concurrent = min(concurrent, max(0, linkCap - tileRecent))
        }
        return concurrent
    }

    /// The viewer will show video on `idx` from the frame stamped `stamp`.
    @inline(__always)
    func claimTile(_ idx: Int, stamp: UInt32) {
        if recordHandoffUS[idx] != 0 {
            if lastEncodeNowUS &- recordHandoffUS[idx] < Self.handoffRechurnWindowUS {
                handoffBackoffUS[idx] = min(Self.handoffMaxBackoffUS, max(handoffStillUS, handoffBackoffUS[idx]) * 2)
            }
            recordHandoffUS[idx] = 0
        }
        videoShown[idx] = true
        videoClaimSeq[idx] = stamp
        handoffDue[idx] = false
        ledger.clearOwed(idx)
    }

    /// False when the message exceeds the video family's body bound (the
    /// viewer would tear the stream down) — nothing is sent.
    func resetVideoFlightTracking() {
        videoFlightStartUS = 0
        videoFlightTargetDrain = 0
        videoFlightSentAfterStart = 0
    }

    /// Delivery time-budget watchdog & two-rung `RESET_STREAM` recovery (§3.7, §4.6).
    /// Monitors FIFO turnover of `transport.videoInFlightBytes` (`pending + stream.unacked()`).
    /// When the flight queued at `videoFlightStartUS` fails to drain within its delivery time
    /// budget (with > `videoDeliveryFinishGraceUS` still left to drain), truncates the stream via
    /// `abortVideoStream()` (`RESET_STREAM` error `1`), clamps `videoRate` to `bytesDrained / budgetElapsed`,
    /// and walks:
    /// - **Rung 1:** compact `~15–25 KB` sync frame under a fresh generation on the replacement `'V'` stream.
    /// - **Rung 2:** abort video, dissolve region (`revealUnchanged: false`), and fall back to
    ///   `SendGovernor`-paced `64×64` tile datagrams (`lossyTiles` `VP8` → lossless `VP8L`/`DELTA`).
    func checkVideoDeliveryBudget(nowUS: UInt64) {
        let inFlight = max(0, transport.videoInFlightBytes)
        // FIFO stream turnover: every byte that was in flight at `videoFlightStartUS`
        // (`videoFlightTargetDrain`) has been delivered and ACKed once `inFlight <= videoFlightSentAfterStart`.
        let initialFlightTurnedOver = videoFlightStartUS != 0 && inFlight <= videoFlightSentAfterStart
        if inFlight == 0 || initialFlightTurnedOver {
            if regionActive, !regionInitialSyncDrained,
               (0..<regionActiveCount).allSatisfy({ regionSlots[$0].startSent }) {
                regionInitialSyncDrained = true
                if isUltraThinVideoRegime {
                    regionLastChangeUS = max(regionLastChangeUS, nowUS)
                    regionQuietTicks = 0
                } else if transport.tracksVideoInFlight,
                          videoRecoveryRung == 0,
                          regionActiveCount == 1,
                          videoInitialSyncBytes >= 49_152,
                          videoInitialSyncSentUS > 0,
                          transport.videoBacklogBytes == 0,
                          (videoNetworkQueueUS ?? 0) < 20_000 {
                    let drainElapsedUS = Self.elapsedUS(nowUS, since: videoInitialSyncSentUS)
                    let minRTT = transport.transportRTT?.minUS ?? srttUS
                    if drainElapsedUS >= max(25_000, minRTT) {
                        let provenBps = Int(UInt64(videoInitialSyncBytes) &* 8_000_000 / max(1, drainElapsedUS))
                        if provenBps >= 8_000_000 {
                            let floorBps = max(Self.gsc4LowRTTStartupFloorBps, provenBps * 3 / 4)
                            if videoRate.noteProvenCleanDeliveryFloor(
                                bitsPerSecond: floorBps,
                                linkCapacity: effectiveVideoLinkCapacity(nowUS: nowUS)
                            ) {
                                applyBitrateCaps()
                            }
                            if regionSlots[0].encoder?.armInitialStartupRefineIfNeeded() == true,
                               regionSlots[0].lastLargeMotionUS == 0 {
                                regionSlots[0].lastLargeMotionUS = max(nowUS, 1)
                            }
                        }
                    }
                }
            }
            if videoFlightStartUS != 0 {
                if videoRecoveryRung == 1, regionActive,
                   regionSlots[0].startSent, stats.videoFramesSent > videoRung1FramesSentAtEntry {
                    videoRecoveryRung = 0
                    regionLastChangeUS = max(regionLastChangeUS, nowUS)
                    regionSlots[0].lastAnyChangeUS = max(regionSlots[0].lastAnyChangeUS, nowUS)
                    regionQuietTicks = 0
                }
                if inFlight > 0 {
                    videoFlightStartUS = max(nowUS, 1)
                    videoFlightTargetDrain = inFlight
                    videoFlightSentAfterStart = 0
                } else {
                    resetVideoFlightTracking()
                }
            }
            return
        }
        guard regionActive, !contentPaused, videoFlightStartUS != 0 else { return }
        // `MockVideoEncoder` is a rate-oblivious rig-only stand-in (fixed quantized LZ4 frames).
        for s in 0..<regionActiveCount {
            let c = regionSlots[s].codec
            if c == MockVideoEncoder.mockCodecID || c == MockVideoEncoder.mockAltCodecID { return }
        }
        let elapsedUS = Self.elapsedUS(nowUS, since: videoFlightStartUS)
        let baseRTTUS = transport.transportRTT?.minUS
            ?? (pingRTTMinUS < .max ? pingRTTMinUS : (srttUS > 0 ? min(srttUS, 300_000) : 200_000))
        var budgetUS = min(Self.videoDeliveryMaxBudgetUS,
                           max(Self.videoDeliveryMinBudgetUS, Self.videoDeliveryBaseBudgetUS &+ 2 &* baseRTTUS))
        if videoRecoveryRung == 1 {
            // Allow for residual cwnd + cold-start datagrams already queued in the bottleneck ahead of Rung 1.
            budgetUS = min(Self.videoDeliveryMaxBudgetUS, budgetUS &+ 1_000_000)
        }
        guard elapsedUS >= budgetUS else { return }

        let totalOffered = max(inFlight, videoFlightTargetDrain + videoFlightSentAfterStart)
        let bytesDrained = max(0, totalOffered - inFlight)
        let remainingFromInitialFlight = max(0, videoFlightTargetDrain - bytesDrained)
        let measuredDrainBps = Int(UInt64(bytesDrained) &* 1_000_000 / max(1, elapsedUS))
        guard measuredDrainBps < Self.videoDeliveryAbortMaxDrainBytesPerSecond else { return }
        // Never abort a `< 16 KB` residual initial flight on Rung 0 just to replace it with a
        // `~15–20 KB` compact sync keyframe, even if a subsequent frame is transiently crossing
        // Mach XPC (`XPCHostTransport.videoBacklogBytes > 0`).
        if videoRecoveryRung == 0,
           remainingFromInitialFlight < Self.videoDeliveryMinRung1RemainingBytes {
            return
        }
        // Stream `'V'` is FIFO: `videoBacklogBytes - videoFlightSentAfterStart` bounds the
        // portion of the tracked initial flight not yet drained into QUIC packets. Allowing
        // `< 64 KB` of transient Mach XPC transit prevents single-frame XPC latency on sparse
        // `< 125 KB/s` UI sessions or uncongested `< 10 ms` LANs from false-tripping Rung 1.
        let unsentInitialBytes = max(0, transport.videoBacklogBytes - videoFlightSentAfterStart)
        if unsentInitialBytes < 65_536 {
            let offeredBps = Int(UInt64(totalOffered) &* 1_000_000 / max(1, elapsedUS))
            if offeredBps < Self.videoDeliveryAbortMaxDrainBytesPerSecond,
               bytesDrained * 2 >= totalOffered,
               (videoSmoothedQueueUS ?? 0) < VideoRateController.queueHighUS {
                return
            }
            if let rtt = transport.transportRTT,
               rtt.minUS > 0,
               rtt.minUS < 10_000,
               rtt.smoothedUS < rtt.minUS &+ VideoRateController.queueLowUS {
                return
            }
        }
        let nearlyDone = measuredDrainBps > 0
            && elapsedUS < budgetUS &* 2
            && UInt64(remainingFromInitialFlight) &* 1_000_000 <= UInt64(measuredDrainBps) &* Self.videoDeliveryFinishGraceUS
        guard !nearlyDone else { return }

        // What drained during a stall says nothing about the link when a LAN path carried
        // far more within the last minute: restart there at a rate the path has proven.
        let provenBps = restartsStalledVideo && isLowRTTLANPath
            ? linkEstimate.provenBytesPerSecond(nowUS: nowUS, sinceUS: lastVideoAbortUS) : 0
        let action: VideoRecovery.Action = videoRecoveryRung != 0 || !transport.canAbortVideoStream ? .tiles
            : provenBps >= Self.videoStallRestartMinBytesPerSecond ? .restart : .compactSync
        var recovery = VideoRecovery(
            action: action, codec: regionSlots[0].codec, elapsedUS: elapsedUS,
            offeredBytes: totalOffered, inFlightBytes: inFlight, backlogBytes: transport.videoBacklogBytes,
            rttUS: transport.transportRTT?.smoothedUS ?? srttUS, minRTTUS: baseRTTUS,
            drainedRate: measuredDrainBps, provenRate: provenBps)
        lastVideoAbortUS = max(nowUS, 1)
        switch action {
        case .restart:
            recoverVideoRung1(measuredDrainBps: max(measuredDrainBps, provenBps / 2), compact: false, nowUS: nowUS)
        case .compactSync:
            recoverVideoRung1(measuredDrainBps: measuredDrainBps, compact: true, nowUS: nowUS)
        case .tiles:
            recoverVideoRung2(measuredDrainBps: measuredDrainBps, nowUS: nowUS)
        }
        // (no encoder started on the replacement stream)
        if videoRecoveryRung == 2 { recovery.action = .tiles }
        onVideoRecovery?(recovery)
    }

    /// `compact` false: a stall on a proven path (`VideoRecovery.Action.restart`). The stream
    /// restarts at Rung 0 with an ordinary sync frame.
    private func recoverVideoRung1(measuredDrainBps: Int, compact: Bool, nowUS: UInt64) {
        guard let factory = videoEncoderFactory, regionPixels != nil else {
            recoverVideoRung2(measuredDrainBps: measuredDrainBps, nowUS: nowUS)
            return
        }
        transport.abortVideoStream()
        stats.videoStreamAborts += 1
        resetVideoFlightTracking()

        let r = regionPixelRect
        let box = regionTileBox
        let targetHz = highRefreshNegotiated ? 120 : 60
        let currentCodec = regionSlots[0].codec
        for idx in 0..<regionActiveCount {
            regionSlots[idx].encoder?.stop()
            regionSlots[idx].encoder = nil
        }
        let drainEstimate = max(measuredDrainBps, linkCapacityBytesPerSecond)
        let previousRung = videoRecoveryRung
        if compact { videoRecoveryRung = 1 }
        var candidates = allowedVideoCodecs
        videoRecoveryRung = previousRung
        let preferThinCompactOverHEVC = hostIsBaseApple7GPU
            && currentCodec == VideoCodec.hevc
            && drainEstimate < 187_500
            && candidates.contains(where: { $0 == VideoCodec.gsc4 || $0 == VideoCodec.av1 })
        if !preferThinCompactOverHEVC,
           currentCodec != 0,
           negotiatedVideoCodecs.contains(currentCodec),
           currentCodec != VideoCodec.gsc4 || !gsc4UnavailableForCurrentGrid,
           currentCodec != VideoCodec.av1 || !av1UnavailableForCurrentGrid {
            candidates.removeAll { $0 == currentCodec }
            candidates.insert(currentCodec, at: 0)
        }
        var started: (encoder: any VideoRegionEncoder, codec: UInt8, generation: UInt32)?
        regionGeneration &+= 1
        let generation = regionGeneration
        for codec in candidates {
            guard let enc = factory(codec) else { continue }
            enc.setColorMode(colorMode)
            enc.setTargetFrameRate(targetHz)
            enc.setLatencyPriority(policyPreferSmoothness)
            if enc.start(width: r.w, height: r.h, onFrame: { [weak self] data, sync, config in
                self?.videoEncoderDelivered(slotIndex: 0, generation: generation, data: data, sync: sync, config: config)
            }) {
                started = (enc, codec, generation)
                break
            }
        }
        guard let s = started else {
            recoverVideoRung2AfterAbort(measuredDrainBps: measuredDrainBps, nowUS: nowUS)
            return
        }

        if compact {
            stats.videoRung1Recoveries += 1
            videoRecoveryRung = 1
        } else {
            stats.videoStallRestarts += 1
        }
        videoRung1FramesSentAtEntry = stats.videoFramesSent
        regionInitialSyncDrained = false
        regionFormedAtUS = nowUS

        regionActiveCount = 1
        regionSplitRow = box.r1 + 1
        videoRate.maxRateBytesPerSecond = VideoRateController.maxRate
        regionSlots[0].active = true
        regionSlots[0].generation = s.generation
        regionSlots[0].tileBox = box
        regionSlots[0].pixelRect = r
        regionSlots[0].pixelByteOffset = 0
        let sbCols = (r.w + 63) / 64
        let sbRows = (r.h + 63) / 64
        regionSlots[0].changedOffset = 0
        regionSlots[0].changedCount = sbCols * sbRows
        regionSlots[0].shownGeneration = nil
        regionSlots[1].active = false
        regionSlots[1].shownGeneration = nil

        regionSlots[0].codec = s.codec
        updateVideoRateBounds()
        videoRate.clampToMeasuredDrain(bytesPerSecond: drainEstimate, nowUS: nowUS, restoring: !compact)
        governor.clampToMeasuredDrain(bytesPerSecond: drainEstimate, nowUS: nowUS)

        beginRegionStream(slotIndex: 0, encoder: s.encoder, codec: s.codec, nowUS: nowUS)
        if compact { s.encoder.setCompactSyncRecovery(true) }
        applyBitrateCaps()
        regionLastChangeUS = nowUS
        regionQuietTicks = 0
        onVideoCodecChanged?(s.codec)
        submitInitialFrames()
    }

    private func recoverVideoRung2(measuredDrainBps: Int, nowUS: UInt64) {
        let canAbort = transport.canAbortVideoStream
        if canAbort {
            transport.abortVideoStream()
            stats.videoStreamAborts += 1
        }
        resetVideoFlightTracking()
        recoverVideoRung2AfterAbort(measuredDrainBps: measuredDrainBps, sendStop: canAbort && transport.canAbortVideoStream, nowUS: nowUS)
    }

    private func recoverVideoRung2AfterAbort(measuredDrainBps: Int, sendStop: Bool = true, nowUS: UInt64) {
        stats.videoRung2Fallbacks += 1
        videoRecoveryRung = 2
        videoSuppressedUntilUS = nowUS &+ Self.videoRung2SuppressUS
        updateVideoRateFloor()
        let drainEstimate = max(measuredDrainBps, linkCapacityBytesPerSecond)
        videoRate.clampToMeasuredDrain(bytesPerSecond: drainEstimate, nowUS: nowUS)
        governor.clampToMeasuredDrain(bytesPerSecond: drainEstimate, nowUS: nowUS)
        dissolveRegion(revealUnchanged: false, sendStop: sendStop, nowUS: nowUS)
    }

    @discardableResult
    func sendVideoMessage(_ message: VideoMessage) -> Bool {
        guard !mediaRevoked else { return false }
        guard let bytes = message.encodedForSend() else {
            return false
        }
        let sendNowUS = max(max(lastEncodeNowUS, latestEngineNowUS), 1)
        lastVideoSentUS = max(lastVideoSentUS, sendNowUS)
        let inFlightBefore = max(0, transport.videoInFlightBytes)
        if inFlightBefore == 0 || videoFlightStartUS == 0 {
            videoFlightStartUS = sendNowUS
            videoFlightTargetDrain = inFlightBefore + bytes.count
            videoFlightSentAfterStart = 0
        } else if Self.elapsedUS(sendNowUS, since: videoFlightStartUS) < 50_000 {
            videoFlightTargetDrain += bytes.count
        } else {
            videoFlightSentAfterStart += bytes.count
        }
        stats.videoBytesSent += bytes.count
        stats.bytesOut += bytes.count
        videoRate.noteHanded(bytes.count)
        transport.sendVideo(Data(bytes))
        return true
    }

    private struct RegionExtractJob: @unchecked Sendable {
        let srcBase: UnsafeRawPointer
        let dstBase: UnsafeMutableRawPointer
        let bytesPerRow: Int
        let rx: Int, ry: Int, rw: Int, rh: Int
        let bandRows: Int

        func run(_ band: Int) {
            let row0 = band * bandRows
            let row1 = min(row0 + bandRows, rh)
            let rowBytes = rw * 4
            if rx == 0 && bytesPerRow == rowBytes {
                dstBase.advanced(by: row0 * rowBytes).copyMemory(
                    from: srcBase.advanced(by: (ry + row0) * bytesPerRow),
                    byteCount: (row1 - row0) * rowBytes)
            } else {
                for row in row0..<row1 {
                    dstBase.advanced(by: row * rowBytes).copyMemory(
                        from: srcBase.advanced(by: (ry + row) * bytesPerRow + rx * 4),
                        byteCount: rowBytes)
                }
            }
        }
    }

    func extractRegion(frame: UnsafeRawBufferPointer, bytesPerRow: Int,
                       into buf: UnsafeMutableRawBufferPointer) {
        let r = regionPixelRect
        let bandRows = 64
        let bands = (r.h + bandRows - 1) / bandRows
        let job = RegionExtractJob(
            srcBase: frame.baseAddress!, dstBase: buf.baseAddress!,
            bytesPerRow: bytesPerRow, rx: r.x, ry: r.y, rw: r.w, rh: r.h,
            bandRows: bandRows)
        if bands >= 4 {
            DispatchQueue.concurrentPerform(iterations: bands) { job.run($0) }
        } else {
            for b in 0..<bands { job.run(b) }
        }
    }
}
