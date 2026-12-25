import GlassActWire // Serial

/// Viewer video regions (§5): a small fixed set of region slots fed by the
/// dedicated video stream, each with its decoder. Video decodes into the
/// overlay layer (never the canvas, INV-8) and marks present-dirty but does
/// NOT touch tileSeq — a tile shows its video only while the frame's stamp
/// is newer than the canvas record, so after STOP the lossless repaint
/// (newer seqs) takes the tile back.
///
/// It owns decoder lifecycle (start / stop / stop-all), the per-frame
/// LWW-gated blit, and the undecodable streak (when to ask for a sync
/// frame, when to give up); the engine keeps the stream deframing, stats,
/// callbacks, the SYNC_REQUEST send and the decision to fail.
///
/// Queue confinement: stored inline in `ViewerEngine` and called only on
/// the engine's confining queue (the app's `applyQueue`); decoders deliver
/// pixels on it, inline for BGRA and by a queue hop for native VT.
struct VideoRegionTable {
    static let slotCount = 4
    /// Concurrent native VideoToolbox + Metal compositing slots (§4.6, §5).
    static let nativeSlotCount = 2
    /// High bit of `overlayRegion[t]`: tile `t` reads from native Metal slot `reg & 0x7F`;
    /// when clear, tile `t` reads from the CPU `overlay` buffer.
    static let overlayRegionNativeBit: UInt8 = 0x80
    static let overlayRegionMask: UInt8 = 0x7F
    /// An undecodable frame asks the host for a sync frame (SYNC_REQUEST,
    /// §3.5) at once, and again at most this often while the region stays
    /// undecodable — encoders send sync frames only on demand, so without
    /// asking, a rebuilt decoder would wait for one until the deadline below.
    /// Matches the host's own minimum interval between answered requests.
    static let syncRequestIntervalUS: UInt64 = 500_000
    /// Last resort: a region still undecodable this long after its first
    /// failed frame fails the session — a reconnect's cold start beats a
    /// frozen region. 2 s leaves room for the answer to the first request
    /// (one RTT plus a sync frame, which on a thin link can take most of a
    /// second to arrive) and for one or two re-asks if that one fails too.
    static let undecodableLimitUS: UInt64 = 2_000_000

    private struct Slot {
        var active = false
        var generation: UInt32 = 0
        var x = 0, y = 0, w = 0, h = 0
        var codec: UInt8 = 0
        var decoder: (any VideoRegionDecoder)?
        var failingSinceUS: UInt64 = 0 // first undecodable frame of the current streak
        var syncRequestedUS: UInt64 = 0 // last SYNC_REQUEST of the current streak
        /// The video stream was replaced under the region (`awaitSyncAll`), or
        /// the decoder stalled and was reset: frames until the next sync frame
        /// are undecodable.
        var awaitingSync = false
        /// A silent stall occurred on this region and has not yet recovered
        /// with a decoded frame: `checkStalls(nowUS:)` keeps pacing
        /// `SYNC_REQUEST` and enforcing `undecodableLimitUS` on `tick` even if
        /// no further video frames arrive.
        var stalled = false
    }

    /// What one video FRAME did.
    struct FrameResult {
        /// No live region matches (region, generation): nothing decoded.
        var dropped = false
        /// Pixel deliveries that reached the overlay (the decoder's
        /// `onPixels` with a well-formed buffer) — 0 or 1 for the in-tree
        /// decoders.
        var blits = 0
        /// The decoder reported success.
        var decoded = true
        /// The frame failed because the decoder hit a silent stall (timeout,
        /// dropped frame, or zero-delivery hang).
        var stalled = false
        /// The frame was a non-sync frame skipped while the region or decoder
        /// was awaiting a sync frame after a stream replacement or prior failure.
        var blockedByResync = false
        /// The region has now been undecodable for longer than
        /// `undecodableLimitUS`: the engine fails the session.
        var undecodableTooLong = false
        /// The frame didn't decode and no SYNC_REQUEST went out for this
        /// region within `syncRequestIntervalUS`: the engine sends one.
        var requestSync = false
    }

    /// A region's decoder for the codec its START names (nil: one this viewer doesn't decode).
    private let decoderFactory: ((UInt8) -> (any VideoRegionDecoder)?)?
    private var slots = [Slot](repeating: Slot(), count: slotCount)

    init(decoders: ((UInt8) -> (any VideoRegionDecoder)?)?) {
        decoderFactory = decoders
    }

    /// One decoder for every codec.
    init(decoderFactory: (() -> any VideoRegionDecoder)?) {
        self.init(decoders: decoderFactory.map { f in { _ in f() } })
    }

    /// Whether region video can be decoded at all (a decoder factory was
    /// supplied) — gates the video-codec caps the viewer advertises.
    var decodesRegions: Bool { decoderFactory != nil }

    /// Codec of the (first) active region, nil when none is live.
    var activeCodec: UInt8? {
        slots.first(where: { $0.active })?.codec
    }

    /// Number of currently active video regions.
    var activeRegionCount: Int {
        slots.reduce(0) { $0 + ($1.active ? 1 : 0) }
    }

    /// START: (re)builds the region's decoder. Returns false — region
    /// dropped — for an out-of-range slot or rect, no decoder factory or none
    /// for the codec, or a codec/config the decoder refuses (the host's
    /// dissolve repaint eventually restores the area losslessly).
    mutating func start(region: Int, generation: UInt32, x: Int, y: Int, w: Int, h: Int,
                        codec: UInt8, config: [UInt8], grid: TileGrid, native: Bool = false,
                        colorMode: ColorMode = .sRGB8) -> Bool {
        guard region < Self.slotCount,
              w >= 1, h >= 1, x + w <= grid.width, y + h <= grid.height,
              let factory = decoderFactory else {
            return false
        }
        slots[region].decoder?.stop()
        slots[region] = Slot()
        guard let decoder = factory(codec) else { return false }
        decoder.setColorMode(colorMode)
        // §4.6, §5: up to `nativeSlotCount` tile-aligned regions (e.g. one
        // pinned full-screen region, or two spatial tandem halves) decode
        // natively to NV12/P010 or BGRA8 IOSurfaces for zero-copy Metal
        // compositing. Unaligned or higher-slot wire-legal rects use the CPU overlay.
        if let nativeDec = decoder as? any NativeVideoRegionDecoder {
            let ts = TileGrid.tileSize
            let evenOK = !nativeDec.nativeRequiresEvenDimensions || (w.isMultiple(of: 2) && h.isMultiple(of: 2))
            let tileAligned = x.isMultiple(of: ts) && y.isMultiple(of: ts)
                && evenOK
                && (x + w == grid.width || w.isMultiple(of: ts))
                && (y + h == grid.height || h.isMultiple(of: ts))
            nativeDec.setRegionOrigin(x: x, y: y)
            nativeDec.setNativeOutput(native && region < Self.nativeSlotCount && tileAligned)
        }
        guard decoder.start(codec: codec, config: config, width: w, height: h) else { return false }
        slots[region] = Slot(active: true, generation: generation,
                             x: x, y: y, w: w, h: h, codec: codec, decoder: decoder)
        return true
    }

    /// FRAME: decodes into the region's rect of the viewer's `overlay`
    /// layer, tile-wise, LWW-gated by the frame's `stamp` (not advancing
    /// tileSeq); `overlaySeq`/`overlayOn` record the stamp each claimed tile
    /// now shows. Tracks the region's undecodable streak and paces its
    /// sync requests.
    mutating func applyFrame(region: Int, generation: UInt32, stamp: UInt32,
                             sync: Bool, claims: VideoClaims = .all, data: [UInt8], nowUS: UInt64,
                             overlay: UnsafeMutableRawBufferPointer, grid: TileGrid,
                             tileSeq: ContiguousArray<UInt32>,
                             dirty: inout DirtyTiles,
                             overlaySeq: inout ContiguousArray<UInt32>,
                             overlayOn: inout ContiguousArray<Bool>,
                             overlayRegion: inout ContiguousArray<UInt8>) -> FrameResult {
        guard region < Self.slotCount,
              slots[region].active,
              slots[region].generation == generation,
              let decoder = slots[region].decoder else {
            return FrameResult(dropped: true)
        }
        let slot = slots[region]
        var blits = 0
        // After a stream reset, an inter frame may predict from frames lost
        // with the old stream, and a decoder can't tell (AV1's reference
        // slots, HEVC's DPB): only a sync frame is decodable then.
        let frameBlockedByResync = !sync
            && (slot.awaitingSync || (decoder as? any NativeVideoRegionDecoder)?.isAwaitingSync == true)
        let decoded = !frameBlockedByResync && decoder.decode(data, sync: sync) { pixels, rowBytes in
            guard rowBytes >= slot.w * 4, pixels.count >= (slot.h - 1) * rowBytes + slot.w * 4 else { return }
            Self.apply(region: region, slot: slot, stamp: stamp, claims: claims, grid: grid, tileSeq: tileSeq,
                       dirty: &dirty, overlaySeq: &overlaySeq, overlayOn: &overlayOn,
                       overlayRegion: &overlayRegion,
                       pixels: pixels, rowBytes: rowBytes, overlay: overlay)
            blits += 1
        }
        return record(region: region, decoded: decoded, blits: blits, nowUS: nowUS,
                      stalled: !frameBlockedByResync && decoder.lastDecodeStalled,
                      blockedByResync: frameBlockedByResync)
    }

    func isAwaitingSync(region: Int, generation: UInt32) -> Bool {
        guard isCurrent(region: region, generation: generation) else { return false }
        return slots[region].awaitingSync
            || (slots[region].decoder as? any NativeVideoRegionDecoder)?.isAwaitingSync == true
    }

    func nativeDecoder(region: Int, generation: UInt32) -> (any NativeVideoRegionDecoder)? {
        guard region < Self.nativeSlotCount,
              isCurrent(region: region, generation: generation),
              let dec = slots[region].decoder as? any NativeVideoRegionDecoder, dec.nativeOutput else { return nil }
        return dec
    }

    /// Native completions use exactly the same claim cursor, LWW gate and
    /// recovery state as synchronous decoders. Only the pixel copy differs.
    mutating func finishNative(region: Int, generation: UInt32, stamp: UInt32, claims: VideoClaims,
                               decoded: Bool, stalled: Bool, blockedByResync: Bool = false,
                               nowUS: UInt64, grid: TileGrid,
                               tileSeq: ContiguousArray<UInt32>, dirty: inout DirtyTiles,
                               overlaySeq: inout ContiguousArray<UInt32>,
                               overlayOn: inout ContiguousArray<Bool>,
                               overlayRegion: inout ContiguousArray<UInt8>) -> FrameResult {
        guard isCurrent(region: region, generation: generation) else { return FrameResult(dropped: true) }
        if decoded {
            Self.apply(region: region, slot: slots[region], stamp: stamp, claims: claims, grid: grid, tileSeq: tileSeq,
                       dirty: &dirty, overlaySeq: &overlaySeq, overlayOn: &overlayOn,
                       overlayRegion: &overlayRegion,
                       pixels: nil, rowBytes: 0, overlay: nil)
        }
        return record(region: region, decoded: decoded, blits: decoded ? 1 : 0, nowUS: nowUS,
                      stalled: stalled, blockedByResync: blockedByResync)
    }

    private static func apply(region: Int, slot: Slot, stamp: UInt32, claims: VideoClaims, grid: TileGrid,
                              tileSeq: ContiguousArray<UInt32>, dirty: inout DirtyTiles,
                              overlaySeq: inout ContiguousArray<UInt32>, overlayOn: inout ContiguousArray<Bool>,
                              overlayRegion: inout ContiguousArray<UInt8>,
                              pixels: UnsafeRawBufferPointer?, rowBytes: Int, overlay: UnsafeMutableRawBufferPointer?) {
        // Tile-wise blit, LWW-gated by the frame's stamp: a tile that a
        // NEWER record already wrote (dissolve repaint that crossed this
        // frame on the datagram path) is left alone; the video write does
        // NOT advance tileSeq — any newer record takes the tile back.
        let ts = TileGrid.tileSize
        let boxC0 = slot.x / ts, boxR0 = slot.y / ts
        let boxCols = (slot.x + slot.w - 1) / ts - boxC0 + 1
        let regTag: UInt8 = pixels == nil ? (Self.overlayRegionNativeBit | UInt8(region)) : UInt8(region)
        // Claims are ascending runs over the same row-major order this
        // loop walks: one cursor, no per-frame allocation.
        var runIndex = 0
        for tr in boxR0...((slot.y + slot.h - 1) / ts) {
            for tc in boxC0...((slot.x + slot.w - 1) / ts) {
                let idx = tr * grid.cols + tc
                var claimed = true
                if case let .runs(runs) = claims {
                    let rel = UInt32((tr - boxR0) * boxCols + (tc - boxC0))
                    while runIndex < runs.count,
                          UInt64(runs[runIndex].start) + UInt64(runs[runIndex].count) <= UInt64(rel) {
                        runIndex += 1
                    }
                    claimed = runIndex < runs.count && runs[runIndex].start <= rel
                }
                guard Serial.newer(stamp, than: tileSeq[idx]) else { continue }
                if let pixels, let overlay {
                    let tx = tc * ts
                    let ty = tr * ts
                    let copyX = max(tx, slot.x)
                    let copyY = max(ty, slot.y)
                    let copyW = min(tx + ts, slot.x + slot.w) - copyX
                    let copyH = min(ty + ts, slot.y + slot.h) - copyY
                    guard copyW > 0, copyH > 0 else { continue }
                    for row in 0..<copyH {
                        overlay.baseAddress!
                            .advanced(by: ((copyY + row) * grid.width + copyX) * 4)
                            .copyMemory(from: pixels.baseAddress!
                                .advanced(by: (copyY - slot.y + row) * rowBytes + (copyX - slot.x) * 4),
                                        byteCount: copyW * 4)
                    }
                }
                // Remember which video this tile shows — only where the
                // frame claims it. An unclaimed tile's overlay pixels
                // still refresh (a re-sharpen shows on tiles still on
                // video), but a tile showing its exact canvas copy stays
                // on it.
                if claimed {
                    overlaySeq[idx] = stamp
                    overlayOn[idx] = true
                    overlayRegion[idx] = regTag
                } else if pixels != nil && overlayOn[idx]
                    && (overlayRegion[idx] & Self.overlayRegionMask) == UInt8(region) {
                    overlayRegion[idx] = UInt8(region)
                }
                // Hidden native pixels need no upload. REVEAL and
                // newer canvas writes mark the tile independently.
                if pixels != nil || (overlayOn[idx] && Serial.newer(overlaySeq[idx], than: tileSeq[idx])) {
                    dirty.mark(idx)
                }
            }
        }
    }

    private mutating func record(region: Int, decoded: Bool, blits: Int, nowUS: UInt64,
                                 stalled: Bool, blockedByResync: Bool = false) -> FrameResult {
        var result = FrameResult(blits: blits, decoded: decoded, blockedByResync: !decoded && blockedByResync)
        if decoded {
            slots[region].awaitingSync = false
            slots[region].stalled = false
            slots[region].failingSinceUS = 0
            slots[region].syncRequestedUS = 0
            return result
        }
        if stalled {
            result.stalled = true
            slots[region].stalled = true
        }
        if slots[region].failingSinceUS == 0 {
            slots[region].failingSinceUS = max(nowUS, 1)
        } else if nowUS >= slots[region].failingSinceUS,
                  nowUS - slots[region].failingSinceUS > Self.undecodableLimitUS {
            result.undecodableTooLong = true
            return result
        }
        if slots[region].syncRequestedUS == 0
            || (nowUS >= slots[region].syncRequestedUS
                && nowUS - slots[region].syncRequestedUS >= Self.syncRequestIntervalUS) {
            slots[region].syncRequestedUS = max(nowUS, 1)
            result.requestSync = true
        }
        return result
    }

    /// Watchdog poll called from `ViewerEngine.tick(nowUS:)` (§5): detects
    /// active region decoders whose submitted frames have gone unanswered past
    /// their stall threshold, resets the stalled session in place, paces
    /// `SYNC_REQUEST`, and returns `true` if a stalled region outlives
    /// `undecodableLimitUS`. Allocates nothing on the idle/healthy path.
    mutating func checkStalls(nowUS: UInt64,
                              onStall: () -> Void,
                              onSyncRequest: (_ region: Int, _ generation: UInt32) -> Void) -> Bool {
        for i in 0..<slots.count {
            guard slots[i].active, let decoder = slots[i].decoder else { continue }
            let newlyStalled = decoder.checkStall(nowUS: nowUS)
            if newlyStalled {
                decoder.resetAfterStall()
                slots[i].awaitingSync = true
                slots[i].stalled = true
                onStall()
            } else if !slots[i].stalled {
                continue
            }
            if slots[i].failingSinceUS == 0 {
                slots[i].failingSinceUS = max(nowUS, 1)
            } else if nowUS >= slots[i].failingSinceUS
                        && nowUS - slots[i].failingSinceUS > Self.undecodableLimitUS {
                return true
            }
            if slots[i].syncRequestedUS == 0
                || (nowUS >= slots[i].syncRequestedUS
                    && nowUS - slots[i].syncRequestedUS >= Self.syncRequestIntervalUS) {
                slots[i].syncRequestedUS = max(nowUS, 1)
                onSyncRequest(i, slots[i].generation)
            }
        }
        return false
    }

    /// Why `region`'s decoder failed its last frame (nil: it doesn't say).
    func lastDecodeFailure(region: Int) -> String? {
        region < Self.slotCount ? slots[region].decoder?.lastDecodeFailure : nil
    }

    /// STOP: tears the region down. False (ignored) unless (region,
    /// generation) is live.
    /// The region's live generation is `generation` (REVEAL's guard).
    func isCurrent(region: Int, generation: UInt32) -> Bool {
        region < Self.slotCount && slots[region].active && slots[region].generation == generation
    }

    mutating func stop(region: Int, generation: UInt32) -> Bool {
        guard region < Self.slotCount,
              slots[region].active,
              slots[region].generation == generation else { return false }
        slots[region].decoder?.stop()
        slots[region] = Slot()
        return true
    }

    /// The video stream was replaced (§5): frames in flight on the old one are
    /// gone, so every live region's next decodable frame is a sync frame. A
    /// Host that saw the loss dissolves the region (its STOP and repaint, then
    /// a new START, follow on the new stream); one that didn't answers the
    /// region's SYNC_REQUEST, and it recovers in place.
    mutating func awaitSyncAll() {
        for i in 0..<slots.count where slots[i].active {
            slots[i].awaitingSync = true
            if let dec = slots[i].decoder as? any NativeVideoRegionDecoder, dec.nativeOutput {
                dec.resetForStreamReplacement()
            }
        }
    }

    /// Stops every region's decoder and clears all slots (in-session
    /// geometry change: regions are old-canvas scoped). Stale frames are then
    /// dropped by the generation guard.
    mutating func stopAll() {
        for i in 0..<slots.count {
            slots[i].decoder?.stop()
            slots[i] = Slot()
        }
    }
}
