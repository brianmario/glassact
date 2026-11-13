/// Measurement only: the "double payment" of the video overlay (§4.6).
///
/// A region tile that changed is paid for as video; when it goes still, the
/// handoff record or the dissolve repaint pays for it again as a lossless
/// tile (a REVEAL is free). This ledger follows each tile's *stay* in video
/// (from the frame that claims it to the moment it leaves), attributes video
/// frame bytes to the tiles each frame claims and lossless tile bytes to the
/// tiles that left video, and logs one event per stay. Off (nil) unless a
/// rig sets `HostEngine.doublePay`; it never changes what is sent.
///
/// Attribution (an encoded frame has no per-tile sizes, so this is an
/// approximation):
/// - a P-frame's bytes split evenly over the tiles it claims (the ones that
///   changed); unchanged tiles code as skips and get nothing;
/// - a sync frame's bytes split over every region tile by a spatial-activity
///   weight (`syncWeight`); claimed tiles and tiles still showing video add
///   it to their stay, tiles already back on their exact canvas copy count
///   as `syncBytesOnExactTiles`;
/// - a tile's lossless bytes are its share of its batch's datagram bytes
///   (its logical payload over the batch's).
///
/// Fixed-size storage, allocated once: no per-frame allocation.
public final class DoublePayLedger: @unchecked Sendable {
    public enum EndKind: UInt8, Sendable {
        /// REVEAL (handoff or dissolve): the canvas already held it, free.
        case reveal = 0
        /// A lossless send confirmed: a settle.
        case settled = 1
        /// Lossless bytes went out, then video claimed the tile again before
        /// a send was confirmed.
        case settledThenReclaimed = 2
    }

    public struct Event: Sendable {
        public var tile: Int32 = 0
        public var kind: EndKind = .reveal
        /// The stay began with a formation frame's claim-all.
        public var formationClaim = false
        /// The stay began with the session's first region (the cold start:
        /// the canvas was empty).
        public var coldStart = false
        public var startUS: UInt64 = 0
        public var lastChangeUS: UInt64 = 0
        public var leaveUS: UInt64 = 0
        public var closeUS: UInt64 = 0
        /// Video bytes over the whole stay, and since the tile's last change
        /// (the frame that coded its final content, plus later sync frames).
        public var stayBytes: Double = 0
        public var finalBytes: Double = 0
        /// Lossless tile bytes after it left video, and how many sends.
        public var settleBytes: Double = 0
        public var sends: Int32 = 0
    }

    public let tileCount: Int
    public let capacity: Int
    public private(set) var eventCount = 0
    public private(set) var eventsDropped = 0
    private let events: UnsafeMutableBufferPointer<Event>

    // Totals (bytes).
    public private(set) var videoFrameBytes: Double = 0
    public private(set) var videoSyncFrameBytes: Double = 0
    public private(set) var videoFrames = 0
    public private(set) var videoSyncFrames = 0
    /// Sync-frame share on tiles already back on their exact canvas copy.
    public private(set) var syncBytesOnExactTiles: Double = 0
    /// P-frames that claimed nothing.
    public private(set) var unattributedFrameBytes: Double = 0
    /// Lossless tile bytes of tiles that had left video (the settle sends).
    public private(set) var settleTileBytes: Double = 0
    /// All lossless tile datagram bytes the ledger saw.
    public private(set) var tileBytes: Double = 0

    private enum State: UInt8 { case none = 0, inVideo = 1, settling = 2 }

    // Per tile.
    private let state: UnsafeMutableBufferPointer<State>
    private let formClaim: UnsafeMutableBufferPointer<Bool>
    private let cold: UnsafeMutableBufferPointer<Bool>
    private let startUS: UnsafeMutableBufferPointer<UInt64>
    private let lastChangeUS: UnsafeMutableBufferPointer<UInt64>
    private let leaveUS: UnsafeMutableBufferPointer<UInt64>
    private let stayBytes: UnsafeMutableBufferPointer<Double>
    private let finalBytes: UnsafeMutableBufferPointer<Double>
    private let settleBytes: UnsafeMutableBufferPointer<Double>
    private let sends: UnsafeMutableBufferPointer<Int32>
    private let claimFrame: UnsafeMutableBufferPointer<UInt32>
    private var frameNo: UInt32 = 0
    /// Scratch for sync-frame weights (one per tile).
    public let weights: UnsafeMutableBufferPointer<Double>
    // The open batch's settle tiles and logical bytes.
    private let packedLogical: UnsafeMutableBufferPointer<Int>
    private let packedList: UnsafeMutableBufferPointer<Int32>
    private var packedCount = 0
    private var batchLogical = 0

    /// Called when a tile that left video is packed for a lossless send,
    /// before the send (bench: the residual-coding sample).
    public var onSettleSend: ((_ tile: Int, _ logicalBytes: Int) -> Void)?

    /// The tile's open stay began with the cold start and the tile never
    /// changed since (the first picture's content).
    public func stayIsColdStart(_ t: Int) -> Bool { t < tileCount && cold[t] && lastChangeUS[t] == startUS[t] }

    public init(tileCount: Int, capacity: Int = 1 << 20) {
        self.tileCount = tileCount
        self.capacity = capacity
        func buf<T>(_ v: T) -> UnsafeMutableBufferPointer<T> {
            let b = UnsafeMutableBufferPointer<T>.allocate(capacity: tileCount)
            b.initialize(repeating: v)
            return b
        }
        events = .allocate(capacity: capacity)
        events.initialize(repeating: Event())
        state = buf(State.none)
        formClaim = buf(false)
        cold = buf(false)
        startUS = buf(0)
        lastChangeUS = buf(0)
        leaveUS = buf(0)
        stayBytes = buf(0)
        finalBytes = buf(0)
        settleBytes = buf(0)
        sends = buf(0)
        claimFrame = buf(0)
        weights = buf(0)
        packedLogical = buf(0)
        packedList = buf(0)
    }

    deinit {
        events.deallocate()
        state.deallocate(); formClaim.deallocate(); cold.deallocate()
        startUS.deallocate(); lastChangeUS.deallocate(); leaveUS.deallocate()
        stayBytes.deallocate(); finalBytes.deallocate(); settleBytes.deallocate()
        sends.deallocate(); claimFrame.deallocate(); weights.deallocate()
        packedLogical.deallocate(); packedList.deallocate()
    }

    public func event(_ i: Int) -> Event { events[i] }

    /// Stays still open (in video, or left and not yet confirmed exact).
    public func openStays(_ body: (_ e: Event, _ settling: Bool) -> Void) {
        for t in 0..<tileCount where state[t] != .none {
            body(snapshot(t, kind: .settled, closeUS: 0), state[t] == .settling)
        }
    }

    private func snapshot(_ t: Int, kind: EndKind, closeUS: UInt64) -> Event {
        Event(tile: Int32(t), kind: kind, formationClaim: formClaim[t], coldStart: cold[t],
              startUS: startUS[t], lastChangeUS: lastChangeUS[t], leaveUS: leaveUS[t], closeUS: closeUS,
              stayBytes: stayBytes[t], finalBytes: finalBytes[t],
              settleBytes: settleBytes[t], sends: sends[t])
    }

    private func close(_ t: Int, kind: EndKind, closeUS: UInt64) {
        if eventCount < capacity {
            events[eventCount] = snapshot(t, kind: kind, closeUS: closeUS)
            eventCount += 1
        } else {
            eventsDropped += 1
        }
        state[t] = .none
        stayBytes[t] = 0
        finalBytes[t] = 0
        settleBytes[t] = 0
        sends[t] = 0
    }

    // MARK: Video

    /// A frame was delivered; returns its number (for `claim`/`syncShare`).
    func beginFrame(bytes: Int, sync: Bool) {
        frameNo &+= 1
        videoFrames += 1
        videoFrameBytes += Double(bytes)
        if sync {
            videoSyncFrames += 1
            videoSyncFrameBytes += Double(bytes)
        }
    }

    /// The delivered frame changed (or first showed) `t`; `share` is its
    /// part of the frame's bytes.
    @inline(__always)
    func claim(_ t: Int, share: Double, formation: Bool, coldStart: Bool, nowUS: UInt64) {
        guard t < tileCount else { return }
        if state[t] == .settling {
            if sends[t] > 0 {
                close(t, kind: .settledThenReclaimed, closeUS: nowUS)
            } else {
                state[t] = .inVideo // never sent: the stay simply goes on
            }
        }
        if state[t] == .none {
            state[t] = .inVideo
            formClaim[t] = formation
            cold[t] = coldStart
            startUS[t] = nowUS
        }
        claimFrame[t] = frameNo
        finalBytes[t] = 0 // earlier content is superseded
        lastChangeUS[t] = nowUS
        stayBytes[t] += share
        finalBytes[t] += share
    }

    @inline(__always)
    func claimedThisFrame(_ t: Int) -> Bool { t < tileCount && claimFrame[t] == frameNo }

    /// A sync frame re-coded `t` without it changing; `showsVideo` is the
    /// engine's belief that the viewer shows video there.
    @inline(__always)
    func syncShare(_ t: Int, share: Double, showsVideo: Bool) {
        guard t < tileCount else { return }
        if showsVideo && state[t] == .inVideo {
            stayBytes[t] += share
            finalBytes[t] += share
        } else {
            syncBytesOnExactTiles += share
        }
    }

    func noteUnattributed(bytes: Double) { unattributedFrameBytes += bytes }

    /// The handoff or a dissolve revealed `t` (the canvas held it).
    func reveal(_ t: Int, nowUS: UInt64) {
        guard t < tileCount, state[t] == .inVideo else { return }
        leaveUS[t] = nowUS
        close(t, kind: .reveal, closeUS: nowUS)
    }

    /// `t` left video for the lossless path (handoff record due, or a
    /// dissolve repaint).
    func leave(_ t: Int, nowUS: UInt64) {
        guard t < tileCount, state[t] == .inVideo else { return }
        state[t] = .settling
        leaveUS[t] = nowUS
    }

    // MARK: Tiles

    @inline(__always)
    func packed(_ t: Int, logicalBytes: Int) {
        batchLogical += logicalBytes
        guard t < tileCount, state[t] == .settling else { return }
        if packedLogical[t] == 0 {
            packedList[packedCount] = Int32(t)
            packedCount += 1
        }
        packedLogical[t] += logicalBytes
        onSettleSend?(t, logicalBytes)
    }

    /// The batch went out as `bytes` datagram bytes.
    func finishBatch(bytes: Int) {
        tileBytes += Double(bytes)
        let logical = batchLogical
        batchLogical = 0
        let n = packedCount
        packedCount = 0
        guard logical > 0 else { return }
        let scale = Double(bytes) / Double(logical)
        for i in 0..<n {
            let t = Int(packedList[i])
            let b = Double(packedLogical[t]) * scale
            packedLogical[t] = 0
            settleBytes[t] += b
            sends[t] += 1
            settleTileBytes += b
        }
    }

    /// A lossless copy of `t` was confirmed.
    func committed(_ t: Int, nowUS: UInt64) {
        guard t < tileCount, state[t] == .settling, sends[t] > 0 else { return }
        close(t, kind: .settled, closeUS: nowUS)
    }
}
