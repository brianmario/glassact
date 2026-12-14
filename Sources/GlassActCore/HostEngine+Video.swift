import Foundation
import GlassActCodec
import GlassActTransport
import GlassActWire

/// Video (§4.6): pinned full-screen region formation, encoder
/// service, per-tile handoff, quality pressure and dissolve.
/// HostEngine extension: encodeQueue-confined like the engine itself.
extension HostEngine {
    // MARK: - Video regions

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

    func effectiveRegionQuietTicksLimit(nowUS: UInt64) -> Int {
        if regionFromColdStart && crispLANMotionGating && crispGate.isEligible(crispLinkSnapshot(nowUS: nowUS)) {
            return CrispMotionGate.coldStartQuietTicks
        }
        return regionQuietLimit
    }

    func effectiveRegionQuietUSLimit(nowUS: UInt64) -> UInt64 {
        if regionFromColdStart && crispLANMotionGating && crispGate.isEligible(crispLinkSnapshot(nowUS: nowUS)) {
            return CrispMotionGate.coldStartQuietUS
        }
        return Self.videoQuietUSLimit &* UInt64(regionQuietLimit) / UInt64(Self.videoQuietTicksLimit)
    }

    /// With high refresh, use the same deadline on a capture, an INV-4
    /// drop or a timer tick. Otherwise keep the released tick shortcut.
    func regionQuietOnCapture(nowUS: UInt64) -> Bool {
        if highRefreshNegotiated {
            return Self.elapsedUS(nowUS, since: regionLastChangeUS) >= effectiveRegionQuietUSLimit(nowUS: nowUS)
        }
        return regionQuietTicks >= effectiveRegionQuietTicksLimit(nowUS: nowUS)
    }

    func canReformVideo(nowUS: UInt64) -> Bool {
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
            // Only count INV-4 drops during active lossless streaming, not
            // while a static post-dissolve repaint is draining.
            if crispLANMotionGating && ledger.pendingRepaintCount == 0 {
                crispGate.noteDroppedBatch(nowUS: nowUS)
            }
            return
        }
        serviceRegion(frame: frame, bytesPerRow: bytesPerRow, dirtyRects: dirtyRects, nowUS: nowUS)
        if regionActive && regionQuietOnCapture(nowUS: nowUS) {
            dissolveRegion(nowUS: nowUS)
        }
    }

    /// `demandCount`: tiles that wanted to send this tick, admitted or
    /// deferred by the governor. Formation keys on it — gated on admitted
    /// tiles alone, a thin (or just-starting) link's small budget would keep
    /// big motion off video, the cheaper path exactly there.
    func videoPhase(frame: UnsafeRawBufferPointer, bytesPerRow: Int,
                    dirtyRects: [DirtyRect]?, demandCount: Int,
                    packedBytes: Int = 0, heavyTiles: Int = 0,
                    deferredTiles: Int = 0, encodeDurationUS: UInt64 = 0,
                    nowUS: UInt64) {
        videoTickCounter += 1
        // A 3-tick guard after a dissolve only prevents same-instant thrash.
        // The trigger is CHURN, not qualification: a dissolve repaint's cold
        // tiles qualify for their whole ACK round trip, and any lost to
        // datagram loss re-qualify again on timeout — counting those would
        // re-form the full-screen region from its own repaint on a static
        // screen.
        if !regionActive
            && demandCount >= Self.pinnedFormMinTiles
            && canReformVideo(nowUS: nowUS)
            && churningCandidateCount(atLeast: Self.pinnedFormMinTiles) {
            var shouldForm = true
            var formedReason: CrispMotionGate.FormReason?
            if crispLANMotionGating {
                let decision = crispGate.evaluate(
                    link: crispLinkSnapshot(nowUS: nowUS),
                    tick: CrispMotionGate.TickMetrics(
                        nowUS: nowUS,
                        packedBytes: packedBytes,
                        heavyTiles: heavyTiles,
                        deferredTiles: deferredTiles,
                        encodeDurationUS: encodeDurationUS,
                        droppedBatchesSinceLastCheck: 0
                    )
                )
                switch decision {
                case .stayLossless:
                    stats.crispTicksHeldLossless += 1
                    shouldForm = false
                case let .formVideo(reason):
                    shouldForm = true
                    if reason != .ineligibleLink { formedReason = reason }
                }
            }
            if shouldForm {
                formRegion(frame: frame, bytesPerRow: bytesPerRow, nowUS: nowUS, coldStart: false)
                if regionActive {
                    if let reason = formedReason {
                        stats.crispVideoFormations += 1
                        switch reason {
                        case .sustainedBytes: stats.crispFormBytes += 1
                        case .sustainedTiles: stats.crispFormTiles += 1
                        case .sustainedEncodeTime: stats.crispFormEncode += 1
                        case .backpressure: stats.crispFormBackpressure += 1
                        case .ineligibleLink: break
                        }
                    }
                    return
                }
            }
        }
        noteObservedHashes()
        if regionActive {
            serviceRegion(frame: frame, bytesPerRow: bytesPerRow, dirtyRects: dirtyRects, nowUS: nowUS)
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

    /// Forms the full-screen region (trimmed to even pixel dimensions —
    /// HEVC 4:2:0 needs them) and submits its first frame as a sync frame.
    func formRegion(frame: UnsafeRawBufferPointer, bytesPerRow: Int, nowUS: UInt64, coldStart: Bool = false) {
        guard let factory = videoEncoderFactory, !videoStalled else { return }
        let c0 = 0, r0 = 0
        var c1 = grid.cols - 1
        var r1 = grid.rows - 1
        let ts = TileGrid.tileSize
        let x = 0, y = 0
        // Drop edge tiles that would make pixel dims odd (HEVC 4:2:0).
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
        // Try negotiated codecs in preference order; a codec whose encoder
        // won't start simply yields to the next.
        regionGeneration &+= 1
        let generation = regionGeneration
        var started: (encoder: any VideoRegionEncoder, codec: UInt8)?
        for codec in allowedVideoCodecs {
            guard let encoder = factory(codec) else { continue }
            encoder.setColorMode(colorMode)
            if encoder.start(width: w, height: h, onFrame: { [weak self] data, sync, config in
                self?.videoEncoderDelivered(generation: generation, data: data, sync: sync, config: config)
            }) {
                started = (encoder, codec)
                break
            }
        }
        guard let (encoder, startedCodec) = started else { return }
        if startedCodec != negotiatedVideoCodecs.first, !videoAV1FromGlassAct, !linkRoom.hasRoom,
           negotiatedVideoCodecs.first.map(LinkRoomPolicy.governs) == true {
            stats.videoRegionsWithoutAV1 += 1
        }
        regionActive = true
        regionFromColdStart = coldStart
        regionColdStartHeavyStreak = 0
        crispGate.reset()
        regionTileBox = (c0, r0, c1, r1)
        regionPixelRect = (x, y, w, h)
        regionQuietTicks = 0
        regionLastChangeUS = nowUS
        regionUpgradeFailed = false
        regionShownGeneration = nil
        beginRegionStream(encoder, codec: startedCodec, nowUS: nowUS)
        let neededBytes = w * h * 4
        if regionPixels == nil || regionPixelsCapacity < neededBytes {
            regionPixels?.deallocate()
            regionPixels = .allocate(byteCount: neededBytes, alignment: 16_384)
            regionPixelsCapacity = neededBytes
        }
        let neededChanged = ((w + 63) / 64) * ((h + 63) / 64)
        if regionChanged == nil || regionChangedCapacity < neededChanged {
            regionChanged?.deallocate()
            regionChanged = .allocate(capacity: neededChanged)
            regionChangedCapacity = neededChanged
        }
        regionChanged!.baseAddress!.initialize(repeating: 0, count: neededChanged)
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
        onVideoCodecChanged?(startedCodec)
        traceDrag("region form tick=\(videoTickCounter) box=(\(c0),\(r0))-(\(c1),\(r1)) bytesOut=\(stats.bytesOut)")
        extractRegion(frame: frame, bytesPerRow: bytesPerRow, into: regionPixels!)
        refreshQuietSinceUS = 0
        submitRegionFrame(forceSync: true)
    }

    /// A new stream for the region (`regionTileBox`, `regionPixelRect`): `encoder`, already
    /// started under `regionGeneration`, with the policy's settings; its first frame, a sync
    /// frame, goes with a VIDEO_START and claims every tile.
    func beginRegionStream(_ encoder: any VideoRegionEncoder, codec: UInt8, nowUS: UInt64) {
        regionEncoder = encoder
        regionChangesKnown = false  // (its first frame has no frame before it)
        regionCodec = codec
        if effectiveQualityLevel > 0 { encoder.setQualityLevel(effectiveQualityLevel) } // carry policy+level across form
        encoder.setBitrateCap(videoRate.bitrateCap)
        if let qp = regionMaxFrameQP { encoder.setMaxFrameQP(qp) }
        if smoothFloor { encoder.setSmoothMotion(true) }
        if policyPreferSharpness { encoder.setPreferSharpness(true) }
        encoder.setReducedFrames(reducedFramesNegotiated && codec == VideoCodec.av1)
        regionStartSent = false
        regionFrameSeq = 0
        regionFramesPending = 0
        regionPendingSyncs = 0
        regionPendingSinceUS = 0
        regionSubmitHead = 0
        if codec != lastFrameEstimateCodec {
            regionFrameBytesEWMA = 0
            regionSyncBytesEWMA = 0
            lastFrameEstimateCodec = codec
        }
        regionEmptyDeliveries = 0
        syncRequestPending = false // the new generation starts on a sync frame
        resetClaimsInFlight()
        let (c0, r0, c1, r1) = regionTileBox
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
        for t in claimPendingTiles { claimPending[Int(t)] = false }
        claimPendingTiles.removeAll(keepingCapacity: true)
    }

    /// Moves the live region to the codec the link allows first (`allowedVideoCodecs`) when it
    /// ranks ahead of the region's: AV1 once the link has room, or once its encoder is ready (the
    /// factory has none until then). A region keeps its codec until it dissolves otherwise, and a
    /// moving screen (a lock screen's video, a full-screen movie) never does: live (26.11.2,
    /// 2026-11-18) a lock screen ran HEVC for as long as it was shown, at 19 Mbit/s.
    ///
    /// In place, without a STOP: a new generation's VIDEO_START (the Viewer rebuilds the
    /// region's decoder, as every release has) and a sync frame over the overlay, so the screen
    /// keeps showing video and nothing is repainted. Only upward: on a link that lost its room
    /// the region keeps AV1 until it dissolves, since a whole-screen sync frame mid-motion costs
    /// most there (BENCHMARKS "AV1 only while the link has room"). Judged once a second.
    func upgradeRegionCodec(nowUS: UInt64) {
        guard upgradesLiveRegions, regionActive, !regionUpgradeFailed, let factory = videoEncoderFactory,
              let best = allowedVideoCodecs.first, best != regionCodec,
              let rank = negotiatedVideoCodecs.firstIndex(of: best),
              rank < negotiatedVideoCodecs.firstIndex(of: regionCodec) ?? Int.max,
              let encoder = factory(best) else { return }
        let generation = regionGeneration &+ 1
        let r = regionPixelRect
        encoder.setColorMode(colorMode)
        guard encoder.start(width: r.w, height: r.h, onFrame: { [weak self] data, sync, config in
            self?.videoEncoderDelivered(generation: generation, data: data, sync: sync, config: config)
        }) else {
            regionUpgradeFailed = true
            return
        }
        // The old stream's frames still in its encoder come back under the old generation and
        // are dropped (`videoEncoderDelivered`); its frames in flight are older than the START.
        regionEncoder?.stop()
        if regionStartSent { regionShownGeneration = regionGeneration }  // (else still the one before)
        regionGeneration = generation
        beginRegionStream(encoder, codec: best, nowUS: nowUS)
        stats.videoCodecUpgrades += 1
        onVideoCodecChanged?(best)
        traceDrag("region codec upgrade tick=\(videoTickCounter) codec=\(best) bytesOut=\(stats.bytesOut)")
        submitRegionFrame(forceSync: true)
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
        var changedTiles = 0
        if mayTouch, let current = regionPixels {
            // Fused in-place diff + update: compares `frame` directly against
            // `regionPixels` in parallel across all tile bands and writes only
            // differing tiles (zero writes on unchanged rows; keeps quiescence
            // and claims independent of dirty-rect accuracy, and feeds exact
            // per-64×64 change maps to incremental YUV conversion).
            changedTiles = diffAndUpdateRegion(frame: frame, bytesPerRow: bytesPerRow,
                                               pixels: current, nowUS: nowUS)
        }
        let changed = changedTiles > 0
        // Re-sharpen bookkeeping: how much of the region this update touched
        // (dirty rects; unknown counts as all of it).
        let regionArea = regionPixelRect.w * regionPixelRect.h
        if changed || missedDamage {
            let damage = dirtyRects.map { regionDamagePixels($0) } ?? regionArea
            if damage * Self.refreshSmallUpdateDivisor >= regionArea {
                refreshDamagePixels += damage
                refreshQuietSinceUS = 0
            } else if refreshQuietSinceUS == 0 {
                refreshQuietSinceUS = nowUS
            }
        } else if refreshQuietSinceUS == 0 {
            refreshQuietSinceUS = nowUS
        }
        let refresh = refreshDue(nowUS: nowUS, regionArea: regionArea)
        // The viewer's decoder is waiting for a sync frame: send one now,
        // changed or not (a static region's next frame might be far off).
        let forced = refresh || syncRequestDue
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
                if changedTiles >= promoteTiles {
                    regionColdStartHeavyStreak += 1
                    if regionColdStartHeavyStreak >= CrispMotionGate.coldStartPromoteStreak {
                        regionFromColdStart = false
                    }
                } else {
                    regionColdStartHeavyStreak = 0
                }
            }
            let lowActivity = changedTiles < quietThreshold
            if lowActivity {
                regionQuietTicks += 1
            } else {
                regionQuietTicks = 0
                regionLastChangeUS = nowUS
            }
            if submitRegionFrame(forceSync: forced) && refresh { stats.videoRefreshes += 1 }
        } else {
            if regionFromColdStart { regionColdStartHeavyStreak = 0 }
            regionQuietTicks += 1
            if forced && submitRegionFrame(forceSync: true) && refresh { stats.videoRefreshes += 1 }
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
        guard handoffActive, regionStartSent, let pixels = regionPixels else { return }
        let r = regionPixelRect
        let (c0, r0, c1, r1) = regionTileBox
        var reveal: [UInt8] = []
        var revealed = 0
        // Hashing is the cost here (16 KB a tile): only tiles that could be
        // revealed are hashed, and at most `handoffHashesPerTick` a tick —
        // after a drag thousands go still at once, and one tick hashing them
        // all is a visible encode spike. The rest wait a tick or two.
        var hashBudget = Self.handoffHashesPerTick
        // Records only while something keeps the region alive (a real
        // change within the last second): a region whose motion stopped is
        // about to dissolve, and its dissolve repaints the same tiles for
        // about half the bytes (photos' final settle: 9 MB vs 20 MB).
        let recordsAllowed = refreshQuietSinceUS != 0 && nowUS &- refreshQuietSinceUS >= Self.handoffRecordQuietUS
            && nowUS &- regionLastChangeUS < Self.handoffRecordActiveUS
        for row in r0...r1 {
            for col in c0...c1 {
                let idx = row * grid.cols + col
                guard videoShown[idx], nowUS &- regionTileChangedUS[idx] >= handoffStillUS else { continue }
                let t = ledger[idx]
                guard t.inflightSeq == 0 else { continue } // its confirmation decides
                if t.ackedHash != 0 && stillHash[idx] == 0 {
                    guard hashBudget > 0 else { continue }
                    hashBudget -= 1
                    let (x, y, tw, th) = grid.rect(of: idx)
                    stillHash[idx] = XXH64.hashRows(frame: UnsafeRawBufferPointer(pixels), bytesPerRow: r.w * 4,
                                                    x: x - r.x, y: y - r.y, tw: tw, th: th)
                }
                if t.ackedHash != 0 && t.ackedHash == stillHash[idx] {
                    // Free: the canvas already holds it — no backoff.
                    if reveal.isEmpty { reveal = [UInt8](repeating: 0, count: (grid.count + 7) / 8) }
                    reveal[idx >> 3] |= 1 << UInt8(idx & 7)
                    videoShown[idx] = false
                    handoffDue[idx] = false
                    ledger.clearOwed(idx)
                    revealed += 1
                } else if recordsAllowed && !handoffDue[idx],
                          nowUS &- regionTileChangedUS[idx] >= max(handoffStillUS, handoffBackoffUS[idx]) {
                    handoffDue[idx] = true
                    ledger.scheduleRepaint(idx)
                }
            }
        }
        if revealed > 0, sendVideoMessage(.reveal(region: 0, generation: regionGeneration, tiles: reveal)) {
            stats.overlayHandoffReveals += revealed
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

    /// A re-sharpening keyframe is owed: the region has been quiet for a
    /// while after large changes (or the budget has grown well past the one
    /// the last keyframe was coded under), and the last keyframe wasn't
    /// recent.
    func refreshDue(nowUS: UInt64, regionArea: Int) -> Bool {
        guard regionStartSent, refreshQuietSinceUS != 0,
              nowUS &- refreshQuietSinceUS >= Self.refreshQuietUS,
              nowUS &- lastRegionSyncUS >= Self.refreshMinIntervalUS,
              // Only while something still keeps the region alive (the
              // handoff's own test). Once nothing has, the region is
              // counting down to its dissolve, whose lossless repaint makes
              // it exact anyway: a keyframe then is a full-screen burst
              // for a second or two of sharper video.
              nowUS &- regionLastChangeUS < Self.handoffRecordActiveUS else { return false }
        let damaged = refreshDamagePixels * Self.refreshDamageDivisor >= max(1, regionArea)
        let cap = videoRate.bitrateCap ?? Int.max
        let budgetGrew = capAtLastSync > 0 && cap / Self.refreshCapGrowth >= capAtLastSync
        return damaged || budgetGrew
    }

    /// SYNC_REQUEST (§3.5), viewer → host: the viewer's decoder for
    /// (region, generation) can't decode and waits for a sync frame. Only the
    /// live region's current generation counts — a stale request (the
    /// region dissolved or re-formed, and a new generation starts on a sync
    /// frame anyway) or one before START is ignored. It is only noted here:
    /// the next serviced tick answers it, no closer than
    /// `syncRequestMinIntervalUS` to the previous answer.
    func noteSyncRequest(region: UInt8, generation: UInt32) {
        guard state == .running, regionActive, regionStartSent,
              region == 0, generation == regionGeneration else {
            stats.videoSyncRequestsIgnored += 1
            return
        }
        stats.videoSyncRequests += 1
        syncRequestPending = true
    }

    /// A SYNC_REQUEST is owed and the rate limit allows answering it now.
    var syncRequestDue: Bool {
        syncRequestPending
            && (lastRequestedSyncUS == 0
                || lastEncodeNowUS &- lastRequestedSyncUS >= Self.syncRequestMinIntervalUS)
    }

    /// Answering a SYNC_REQUEST: the viewer dropped every frame since its
    /// decoder broke, claims included, so a tile the host believes shows
    /// video may show stale overlay pixels — or its old canvas copy —
    /// there. The sync frame claims all of those again (tiles already back
    /// on their exact canvas copy stay there).
    func reclaimShownTiles() {
        let (c0, r0, c1, r1) = regionTileBox
        for row in r0...r1 {
            for col in c0...c1 {
                let idx = row * grid.cols + col
                guard videoShown[idx], !claimPending[idx] else { continue }
                claimPending[idx] = true
                claimPendingTiles.append(Int32(idx))
            }
        }
    }

    /// Pixels of `rects` inside the region (overlaps may count twice).
    func regionDamagePixels(_ rects: [DirtyRect]) -> Int {
        let r = regionPixelRect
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
    /// Returns the number of changed region tiles and updates `regionChanged` plus
    /// per-tile handoff claims.
    func diffAndUpdateRegion(frame: UnsafeRawBufferPointer, bytesPerRow: Int,
                             pixels: UnsafeMutableRawBufferPointer, nowUS: UInt64) -> Int {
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
        var count = 0
        let sbCols = (r.w + 63) / 64
        for band in 0..<rowCount {
            let marked = regionBandCounts[band]
            guard marked > 0 else { continue }
            count += marked
            let row = r0 + band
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
                    claimPendingTiles.append(Int32(idx))
                }
            }
        }
        return count
    }

    /// The frame just handed to the encoder carries the pending claims.
    func takePendingClaims() {
        var buffer = claimBufferPool.popLast() ?? ContiguousArray<Int32>()
        buffer.removeAll(keepingCapacity: true)
        for t in claimPendingTiles {
            claimPending[Int(t)] = false
            buffer.append(t)
        }
        claimPendingTiles.removeAll(keepingCapacity: true)
        claimsInFlight.append(buffer)
    }

    /// Claims of a frame that never made it (dropped encode): they ride the
    /// next one.
    func returnClaims(_ buffer: ContiguousArray<Int32>) {
        for t in buffer where !claimPending[Int(t)] {
            claimPending[Int(t)] = true
            claimPendingTiles.append(t)
        }
        recycleClaims(buffer)
    }

    func recycleClaims(_ buffer: ContiguousArray<Int32>) {
        if claimBufferPool.count < 8 { claimBufferPool.append(buffer) }
    }

    /// A new generation (formation): its first frame claims
    /// everything, so queued claims are moot — and frames of the old
    /// generation still in the encoder are dropped by the generation guard
    /// before they would consume an entry.
    func resetClaimsInFlight() {
        while let buffer = claimsInFlight.popLast() { recycleClaims(buffer) }
    }

    /// `claimed` (grid tile indices) as region-relative runs.
    func claimRuns(_ claimed: ContiguousArray<Int32>) -> [VideoClaims.TileRun] {
        let (c0, r0, c1, _) = regionTileBox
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

    /// Estimated encoded bytes of frames already submitted to the async encoder
    /// and not yet delivered. Separate inter/sync EWMAs keep keyframes from
    /// inflating normal P-frame estimates while accounting for an in-flight
    /// sync frame.
    var pendingVideoBytes: Int {
        guard regionFramesPending > 0 else { return 0 }
        let syncs = min(regionPendingSyncs, regionFramesPending)
        let inters = regionFramesPending - syncs
        let syncEst = regionSyncBytesEWMA > 0 ? regionSyncBytesEWMA : regionFrameBytesEWMA
        return Int(Double(syncs) * syncEst + Double(inters) * regionFrameBytesEWMA)
    }

    /// Newest-wins pacing (the video-path INV-4): a frame is submitted only
    /// when the encoder pipeline and the transport backlog have room; a
    /// skipped frame is simply superseded by the next changed capture.
    /// Real transport-backlog skips with the encoder keeping up are bandwidth
    /// pressure for the quality ladder; self-imposed pacing skips (token
    /// bucket or estimated in-flight encoder bytes) do not mark `hostLimited`
    /// or bandwidth pressure; pipeline-full skips are CPU, which a cheaper
    /// bitrate would not help. True when the frame went to the encoder.
    @discardableResult
    func submitRegionFrame(forceSync: Bool) -> Bool {
        guard let encoder = regionEncoder, let pixels = regionPixels else { return false }
        // Time, not bytes: the allowance is ~60 ms at the measured drain
        // rate (VideoRateController). A byte limit (512 KB) would be 1.6 s of
        // lag at the 2.5 Mbps a remote Wi-Fi link carries.
        let backlog = transport.videoBacklogBytes
        let backoffsBefore = videoRate.backoffs
        if videoRate.observe(nowUS: lastEncodeNowUS, backlogBytes: backlog, networkQueueUS: videoSmoothedQueueUS,
                             freshQueueUS: freshQueueSignal ? videoPingQueueUS : nil,
                             linkCapacity: linkCapacityBytesPerSecond) {
            regionEncoder?.setBitrateCap(videoRate.bitrateCap)
        }
        // A real network-queue backoff (both smoothed and fresh queue > 60 ms
        // while actively offering) proves the path's bottleneck is full even
        // when a deep router buffer keeps `transport.videoBacklogBytes == 0`.
        if videoRate.backoffs > backoffsBefore {
            noteLimited(nowUS: lastEncodeNowUS)
        }
        let encoderFull = regionFramesPending >= min(max(1, encoder.maxPendingFrames), Self.videoPendingFramesCap)
        let gate = videoRate.frameGate(backlogBytes: backlog, pendingBytes: pendingVideoBytes)
        if gate == .backlog {
            stats.videoBacklogSkips += 1
            noteLimited(nowUS: lastEncodeNowUS)
            // Bandwidth pressure: real transport backlog is full. If the encoder
            // is NOT also full, this is the NETWORK, not the CPU → step quality
            // down (cheaper bytes). If the encoder IS full too, it's CPU
            // pressure, which newest-wins skipping already absorbs.
            notePressure(bandwidth: true, cpu: encoderFull)
            evaluateQualityPressure()
            return false
        }
        // Queueing, not distance: a 250 ms path with an empty queue is not
        // pressure. Transports without an RTT view fall back to PING SRTT.
        let queued = videoNetworkQueueUS.map { $0 > Self.videoQualityQueueUS } ?? (srttUS > Self.videoQualitySrttUS)
        notePressure(bandwidth: queued, cpu: encoderFull)
        evaluateQualityPressure()
        guard !encoderFull else {
            stats.videoEncoderFullSkips += 1
            return false
        }
        guard gate == .allow else {
            // Self-imposed pacing (token bucket or estimated in-flight encoder
            // bytes): the transport itself isn't backlogged, so do not mark
            // `hostLimited` (which would feed our paced rate back into
            // `LinkEstimate` as link capacity and ratchet down) or charge
            // false bandwidth pressure.
            stats.videoPacingSkips += 1
            return false
        }
        let submitSlot = (regionSubmitHead + regionFramesPending) % Self.videoPendingFramesCap
        regionSubmitUS[submitSlot] = clock?() ?? 0
        regionSubmitSync[submitSlot] = forceSync
        if forceSync { regionPendingSyncs += 1 }
        if regionFramesPending == 0 { regionPendingSinceUS = max(lastEncodeNowUS, 1) }
        regionFramesPending += 1
        if stats.videoFramesSent == 0 && firstVideoSubmitUS == 0 {
            firstVideoSubmitUS = clock?() ?? lastEncodeNowUS
        }
        let answersRequest = forceSync && syncRequestPending
        if handoffActive {
            if answersRequest { reclaimShownTiles() }
            takePendingClaims()
        }
        let regionByteLen = regionPixelRect.w * regionPixelRect.h * 4
        let changedCount = ((regionPixelRect.w + 63) / 64) * ((regionPixelRect.h + 63) / 64)
        let changed = regionChangesKnown ? regionChanged.map { UnsafeBufferPointer(start: $0.baseAddress, count: changedCount) } : nil
        encoder.encode(bgra: UnsafeRawBufferPointer(start: pixels.baseAddress, count: regionByteLen),
                       forceSync: forceSync, timeUS: lastEncodeNowUS, changed: changed)
        // (what changes from here on is since this frame)
        if let map = regionChanged {
            map.baseAddress!.initialize(repeating: 0, count: changedCount)
            regionChangesKnown = true
        }
        if forceSync {
            // A keyframe re-codes everything at today's budget.
            refreshDamagePixels = 0
            lastRegionSyncUS = lastEncodeNowUS
            capAtLastSync = videoRate.bitrateCap ?? Int.max
        }
        if answersRequest {
            // Any sync frame answers the request (a re-sharpen included);
            // the next answer waits out the minimum interval from this one.
            syncRequestPending = false
            lastRequestedSyncUS = max(lastEncodeNowUS, 1)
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
        guard pingRTTAtUS != 0, lastEncodeNowUS &- pingRTTAtUS < 2_000_000 else { return nil }
        return pingRTTLatestUS &- pingRTTMinUS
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
            regionEncoder?.setQualityLevel(after)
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
            regionEncoder?.setMaxFrameQP(nil)
        } else {
            sharpHealthyStreak += 1
            guard !sharpCeiling, sharpHealthyStreak >= sharpHealthyNeeded else { return }
            sharpCeiling = true
            stats.sharpCeilingOn += 1
            regionEncoder?.setMaxFrameQP(Self.sharpMaxFrameQP)
        }
    }

    /// The frame-QP ceiling the viewer's preference puts in force; nil = the
    /// encoder's default.
    var regionMaxFrameQP: Int? {
        sharpCeiling ? Self.sharpMaxFrameQP : smoothFloor ? Self.smoothMaxFrameQP : nil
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
        regionEncoder?.setMaxFrameQP(regionMaxFrameQP)
        regionEncoder?.setSmoothMotion(want)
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
            regionEncoder?.setMaxFrameQP(nil)
        }
        if !preferSharpness { sharpHealthyStreak = 0; sharpHealthyNeeded = Self.sharpHealthyWindowsMin }
        policyPreferSmoothness = preferSmoothness && !preferSharpness
        updateSmoothFloor()
        regionEncoder?.setPreferSharpness(preferSharpness)
        regionEncoder?.setQualityLevel(effectiveQualityLevel)
    }

    /// Encoder output, on the engine queue (see VideoRegionEncoder contract).
    /// The generation guard drops async stragglers from a dissolved session.
    func videoEncoderDelivered(generation: UInt32, data: [UInt8], sync: Bool, config: [UInt8]?) {
        guard regionActive, generation == regionGeneration else { return }
        if regionFramesPending > 0 {
            if regionSubmitSync[regionSubmitHead] && regionPendingSyncs > 0 {
                regionPendingSyncs -= 1
            }
            regionFramesPending -= 1
            if let clock {
                stats.videoEncodeUSSum &+= clock() &- regionSubmitUS[regionSubmitHead]
                stats.videoEncodeCount += 1
            }
            regionSubmitHead = (regionSubmitHead + 1) % Self.videoPendingFramesCap
            regionPendingSinceUS = regionFramesPending == 0 ? 0 : max(lastEncodeNowUS, 1)
        }
        // This delivery's claims (one entry per submit, in order).
        let claimed: ContiguousArray<Int32>? = handoffActive && !claimsInFlight.isEmpty
            ? claimsInFlight.removeFirst() : nil
        // An empty delivery is a failed or dropped encode (the contract's
        // one-delivery-per-submit pacing). Never put it on the wire; a
        // sustained run means the encoder is broken (e.g. a VT session
        // invalidated by sleep/wake) and the region would freeze for as long
        // as motion lasts — dissolve (lossless repaint) and let a fresh
        // encoder re-form it.
        guard !data.isEmpty else {
            if let claimed { returnClaims(claimed) }
            noteEmptyDelivery()
            return
        }
        // A generation's first frame claims every tile; later ones, what changed.
        let claimAll = !regionStartSent
        if !regionStartSent {
            guard let config, let encoder = regionEncoder else {
                // A frame before START without the config START needs: the
                // first frame, which carries it, failed. This one predicts
                // from a frame the viewer never gets, and so does every one
                // after it: a failed delivery, so a region that can't start
                // dissolves instead of streaming nothing while motion lasts.
                if let claimed { returnClaims(claimed) }
                noteEmptyDelivery()
                return
            }
            let r = regionPixelRect
            guard sendVideoMessage(.start(region: 0, generation: regionGeneration,
                                          x: UInt16(r.x), y: UInt16(r.y),
                                          width: UInt16(r.w), height: UInt16(r.h),
                                          codec: encoder.codecID, config: config)) else {
                dissolveRegion()
                return
            }
            regionStartSent = true
            regionShownGeneration = nil  // (the START replaced it on the Viewer)
        }
        regionEmptyDeliveries = 0
        // The LWW stamp: any record sent from now on carries a seq ≥ this, so
        // a dissolve repaint (strictly later tick → strictly newer seq) beats
        // this frame at the viewer even if the channels cross in flight.
        regionFrameSeq = nextFrameSeq
        var claims = VideoClaims.all
        if handoffActive {
            let (c0, r0, c1, r1) = regionTileBox
            if claimAll {
                for row in r0...r1 {
                    for col in c0...c1 { claimTile(row * grid.cols + col, stamp: regionFrameSeq) }
                }
            } else if let claimed {
                claims = .runs(claimRuns(claimed))
                for t in claimed { claimTile(Int(t), stamp: regionFrameSeq) }
            } else {
                claims = .runs([])
            }
        }
        if let claimed { recycleClaims(claimed) }
        guard sendVideoMessage(.frame(region: 0, generation: regionGeneration,
                                      seq: regionFrameSeq, sync: sync,
                                      captureUS: currentCaptureUS, claims: claims, data: data)) else {
            // A frame too big for the wire can't be skipped either: every
            // later frame predicts from it. Fall back to lossless tiles.
            dissolveRegion()
            return
        }
        stats.videoFramesSent += 1
        let frameSize = Double(data.count)
        if sync {
            regionSyncBytesEWMA = regionSyncBytesEWMA == 0
                ? frameSize : regionSyncBytesEWMA * 0.75 + frameSize * 0.25
        } else {
            // Fast attack (0.5) catches sudden spikes (e.g. Show Desktop) on
            // the first large frame so a 3-frame pipeline doesn't burst;
            // gentler decay (0.25) avoids oscillating on single small frames.
            let alpha = frameSize > regionFrameBytesEWMA ? 0.5 : 0.25
            regionFrameBytesEWMA = regionFrameBytesEWMA == 0
                ? frameSize : regionFrameBytesEWMA * (1 - alpha) + frameSize * alpha
        }
        noteUpdateSent(nowUS: clock?() ?? lastEncodeNowUS)
        if sync { stats.videoSyncBytesSent += data.count }
        if stats.videoFramesSent == 1, let onFirstVideoFrame {
            let now = clock?() ?? lastEncodeNowUS
            onFirstVideoFrame(data.count, sync, now > firstVideoSubmitUS ? now - firstVideoSubmitUS : 0)
        }
    }

    /// The negotiated codecs this link allows, in preference order.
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
        // 10-bit (`pixfmt = 2`) requires HEVC Main10; Glass Act's AV1 encoder is 8-bit only.
        let pool = colorMode.is10Bit ? negotiatedVideoCodecs.filter { $0 != VideoCodec.av1 } : negotiatedVideoCodecs
        guard !videoAV1FromGlassAct && !linkRoom.hasRoom && !policyPreferSmoothness else { return pool }
        let others = pool.filter { !LinkRoomPolicy.governs($0) }
        return others.isEmpty ? pool : others
    }

    /// A successful delivery, a new stream or resuming after a pause
    /// restarts this window. Use engine time, also on simulated links.
    func noteEmptyDelivery() {
        if regionEmptyDeliveries == 0 { regionEmptySinceUS = lastEncodeNowUS }
        regionEmptyDeliveries += 1
        let expired = highRefreshNegotiated
            ? Self.elapsedUS(lastEncodeNowUS, since: regionEmptySinceUS) >= Self.videoEmptyLimitUS
            : regionEmptyDeliveries >= Self.videoMaxEmptyDeliveries
        if expired {
            stats.videoEncoderFailures += 1
            dissolveRegion()
        }
    }

    /// A frame in the encoder longer than this means the encoder stopped
    /// answering (a hardware encode takes ~15 ms; libaom at 5K under 50).
    static let videoEncoderStallUS: UInt64 = 3_000_000

    /// The encoder stopped answering: give its codec up for this session.
    /// Regions form on the next negotiated codec (AV1's stall leaves HEVC);
    /// with none left, lossless tiles carry the screen. Live (2026-10-26) the
    /// system's encoder service went silent for minutes right after a virtual
    /// display came up; with VideoToolbox's calls off the engine's queue the
    /// session keeps running, and this keeps it from waiting on frames that
    /// never come (`VTHEVCRegionEncoder`'s concurrency note). Live
    /// (2026-11-17, 26.11.1) Glass Act's AV1 never delivered its first frame
    /// on an M5 Max, and the session lost HEVC with it.
    func checkEncoderStall(nowUS: UInt64) {
        guard regionActive, regionFramesPending > 0, regionPendingSinceUS != 0,
              nowUS &- regionPendingSinceUS > Self.videoEncoderStallUS else { return }
        let codec = regionCodec
        if !stalledVideoCodecs.contains(codec) { stalledVideoCodecs.append(codec) }
        negotiatedVideoCodecs.removeAll { $0 == codec }
        videoStalled = negotiatedVideoCodecs.isEmpty
        stats.videoEncoderStalls += 1
        onVideoEncoderStalled?(codec, !videoStalled)
        dissolveRegion(revealUnchanged: false, nowUS: nowUS)
    }

    /// `revealUnchanged: false` repaints the whole region — for a lost video
    /// stream, where the STOP carrying the reveal bitmap may never arrive
    /// and only newer records are sure to clear the overlay.
    func dissolveRegion(revealUnchanged: Bool = true, nowUS: UInt64? = nil) {
        guard regionActive else { return }
        let (c0, r0, c1, r1) = regionTileBox
        // The viewer's canvas under the video still holds each
        // tile's ACKed content. A tile whose current content (the last
        // region frame) equals it is revealed for free; every other tile
        // gets a fresh send, stamped newer than all video — which is what
        // drops the overlay there. Only changed tiles cost bytes.
        // The generation the Viewer shows: this one once its START went, else, right after an
        // upgrade, the one before (`regionShownGeneration`); none before a region's first START.
        let shown = regionStartSent ? regionGeneration : regionShownGeneration
        regionShownGeneration = nil
        let reveal = revealUnchanged && shown != nil && regionPixels != nil
        var revealBits = reveal ? [UInt8](repeating: 0, count: (grid.count + 7) / 8) : []
        var revealed = 0
        if let shown {
            if reveal, let pixels = regionPixels {
                let r = regionPixelRect
                for row in r0...r1 {
                    for col in c0...c1 {
                        let idx = row * grid.cols + col
                        let t = ledger[idx]
                        guard t.ackedHash != 0, t.inflightSeq == 0 else { continue }
                        let (x, y, tw, th) = grid.rect(of: idx)
                        let h = XXH64.hashRows(frame: UnsafeRawBufferPointer(pixels), bytesPerRow: r.w * 4,
                                               x: x - r.x, y: y - r.y, tw: tw, th: th)
                        if h == t.ackedHash {
                            revealBits[idx >> 3] |= 1 << UInt8(idx & 7)
                            revealed += 1
                        }
                    }
                }
            }
            sendVideoMessage(.stop(region: 0, generation: shown, reveal: revealBits))
        }
        stats.overlayTilesRevealed += revealed
        regionEncoder?.stop()
        regionEncoder = nil
        regionActive = false
        regionFramesPending = 0
        regionPendingSyncs = 0
        regionPendingSinceUS = 0
        syncRequestPending = false
        resetClaimsInFlight()
        for t in claimPendingTiles { claimPending[Int(t)] = false }
        claimPendingTiles.removeAll(keepingCapacity: true)
        for row in r0...r1 {
            for col in c0...c1 {
                let idx = row * grid.cols + col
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
                        } else {
                            ledger.scheduleRepaint(idx)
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
        lastDissolveUS = nowUS ?? clock?() ?? lastEncodeNowUS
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
    @discardableResult
    func sendVideoMessage(_ message: VideoMessage) -> Bool {
        guard !mediaRevoked else { return false }
        guard let bytes = message.encodedForSend() else {
            return false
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
