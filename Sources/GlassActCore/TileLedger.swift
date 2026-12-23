/// §4.2 — what the host knows about each tile of the viewer's canvas, and
/// the tiles owed a send that dirty rects won't volunteer. Flat arrays
/// indexed by tile. Every transition that INV-9 guards goes through a named
/// operation here: a send overwrites the tile's one in-flight slot, and an
/// ACK or timeout for an older send is ignored.
///
/// Stored inline in `HostEngine` and confined to its encode queue.
struct TileLedger {
    /// Post-dissolve perceptual priority buckets (`4 -> 3 -> 2 -> 1 -> 0`, §4.6, §4.9):
    /// - Tier 1 (`>= priorityTier1Mild`, `score > 24`): visible distortion (including `4:2:0` colored-text
    ///   chroma fringe and mild UI ringing) or unknown canvas/overlay; drains first at full `owedCap`.
    /// - Tier 2 (`<= priorityTransparent`, `score <= 24`): perceptually transparent HVS-masked texture grain (`1`)
    ///   or already RGB pixel-exact on the Viewer's `GSC4` overlay (`0`); drains after Tier 1 for `INV-8` sync.
    static let priorityOverlayExact: UInt8 = 0
    static let priorityTransparent: UInt8 = 1
    static let priorityTier1Mild: UInt8 = 2
    static let priorityTier1Mid: UInt8 = 3
    static let priorityDefault: UInt8 = 4
    static let perceptualJNDScore: UInt16 = 24

    @inline(__always)
    static func repaintPriority(forPerceptualScore score: UInt16) -> UInt8 {
        if score == 0 { return priorityOverlayExact }
        if score <= perceptualJNDScore { return priorityTransparent }
        if score <= 48 { return priorityTier1Mild }
        if score <= 96 { return priorityTier1Mid }
        return priorityDefault
    }

    struct Tile {
        var ackedHash: UInt64 = 0       // exact lossless content the viewer is known to have (0 = unknown/cold/lossy)
        var lossyAckedHash: UInt64 = 0  // transient lossy content the viewer holds (0 = none; never DELTA/SCROLL safe)
        var inflightHash: UInt64 = 0    // 0 = none
        var inflightSeq: UInt32 = 0
        var inflightLossy: Bool = false
    }

    private(set) var tiles: ContiguousArray<Tile>
    // Tiles owed a send that dirty rects will not volunteer — a dissolved
    // video region's repaint, timed-out tiles on an otherwise-static screen,
    // governor-deferred COLD tiles, or settled lossy tiles. Settle work: the
    // settle-drain probe and VP8L gating count these.
    private var pendingRepaint: ContiguousArray<Bool>
    private var repaintPriority: ContiguousArray<UInt8>
    private(set) var pendingRepaintCount = 0
    private var bucket0 = 0
    private var bucket1 = 0
    private var bucket2 = 0
    private var bucket3 = 0
    private var bucket4 = 0
    // Governor-deferred WARM tiles (changed vs ACKed, budget exhausted).
    // Dirty rects only report a tile when it changes again, so a tile that
    // changed once and was deferred would strand stale while captures stay
    // active elsewhere (the quiet-gap full scan never fires). Re-volunteered
    // like pendingRepaint, but deliberately NOT settle work — churn
    // overload is not a settle drain.
    private var carry: ContiguousArray<Bool>
    private(set) var carryCount = 0
    var hasOwed: Bool { carryCount > 0 || pendingRepaintCount > 0 }
    var hasMultiTierRepaints: Bool { pendingRepaintCount > 0 && bucket4 < pendingRepaintCount }
    var tier1RepaintCount: Int { bucket4 + bucket3 + bucket2 }
    var tier2RepaintCount: Int { bucket1 + bucket0 }
    // Tiles whose latest viewer paint is (or may be) lossy (#121): owe an exact
    // lossless settle once the tile holds still (INV-8). Cleared only when an
    // exact lossless copy commits (ACK, keyframe, scroll promotion) or a video
    // region takes over.
    private(set) var lossyPending: ContiguousArray<Bool>
    private(set) var lossyPendingCount = 0

    init(count: Int) {
        tiles = ContiguousArray(repeating: Tile(), count: count)
        pendingRepaint = ContiguousArray(repeating: false, count: count)
        repaintPriority = ContiguousArray(repeating: Self.priorityDefault, count: count)
        carry = ContiguousArray(repeating: false, count: count)
        lossyPending = ContiguousArray(repeating: false, count: count)
    }

    @inline(__always)
    func priority(of idx: Int) -> UInt8 { repaintPriority[idx] }

    @inline(__always)
    func repaintBucketCount(_ p: UInt8) -> Int {
        switch p {
        case 0: return bucket0
        case 1: return bucket1
        case 2: return bucket2
        case 3: return bucket3
        default: return bucket4
        }
    }

    @inline(__always)
    private var highestNonEmptyRepaintBucket: UInt8 {
        if bucket4 > 0 { return 4 }
        if bucket3 > 0 { return 3 }
        if bucket2 > 0 { return 2 }
        if bucket1 > 0 { return 1 }
        return 0
    }

    @inline(__always)
    private mutating func adjustBucket(_ p: UInt8, by delta: Int) {
        switch p {
        case 0: bucket0 += delta
        case 1: bucket1 += delta
        case 2: bucket2 += delta
        case 3: bucket3 += delta
        default: bucket4 += delta
        }
    }

    @inline(__always)
    subscript(_ idx: Int) -> Tile { tiles[idx] }

    // MARK: Queries

    /// §4.3 step 3: send iff the content differs from both what the viewer
    /// has and what is already in flight to it. When `allowLossy` is false
    /// (normal lossless or lossless settle), a lossy ACKed or lossy in-flight
    /// copy never suppresses an exact lossless send.
    @inline(__always)
    func qualifies(_ idx: Int, hash: UInt64, allowLossy: Bool = false) -> Bool {
        let t = tiles[idx]
        if allowLossy {
            return hash != t.ackedHash && hash != t.lossyAckedHash && hash != t.inflightHash
        }
        let exactInflight = t.inflightLossy ? 0 : t.inflightHash
        return hash != t.ackedHash && hash != exactInflight
    }

    /// ACKed with nothing in flight: the viewer's copy is known exactly
    /// (the only state a DELTA base or a scroll source may rely on — INV-3).
    @inline(__always)
    func isSettled(_ idx: Int) -> Bool {
        tiles[idx].ackedHash != 0 && tiles[idx].inflightSeq == 0
    }

    // MARK: Transitions

    /// INV-9: a send of `hash` in batch `seq` takes the tile's one in-flight
    /// slot, overwriting any older send's. A lossy send clears `ackedHash` at
    /// send time (the viewer may apply lossy pixels before its ACK lands, so
    /// DELTA/SCROLL must never rely on the previous exact copy — INV-3) and
    /// marks the tile as owing a lossless settle.
    @inline(__always)
    mutating func markInflight(_ idx: Int, hash: UInt64, seq: UInt32, lossy: Bool = false) {
        tiles[idx].inflightHash = hash
        tiles[idx].inflightSeq = seq
        tiles[idx].inflightLossy = lossy
        if !pendingRepaint[idx] {
            repaintPriority[idx] = Self.priorityDefault
        }
        if lossy {
            tiles[idx].ackedHash = 0
            markLossyPending(idx)
        }
    }

    /// The send in batch `seq` was confirmed. Commits `hash` iff that send
    /// still owns the slot (INV-9 — an ACK for an overwritten send is stale);
    /// returns whether it did.
    @discardableResult
    mutating func commit(_ idx: Int, seq: UInt32, hash: UInt64, lossy: Bool = false) -> Bool {
        guard tiles[idx].inflightSeq == seq else { return false }
        if !pendingRepaint[idx] {
            repaintPriority[idx] = Self.priorityDefault
        }
        if lossy {
            tiles[idx] = Tile(ackedHash: 0, lossyAckedHash: hash)
            markLossyPending(idx)
        } else {
            tiles[idx] = Tile(ackedHash: hash)
            clearLossyPending(idx)
        }
        return true
    }

    /// The send in batch `seq` timed out. If it still owns the slot, the
    /// viewer's copy is unknown (it may have applied it without the
    /// confirmation arriving): clear the slot and mark the tile cold.
    /// Returns whether it did.
    @discardableResult
    mutating func invalidate(_ idx: Int, seq: UInt32) -> Bool {
        guard tiles[idx].inflightSeq == seq else { return false }
        tiles[idx].inflightHash = 0
        tiles[idx].inflightSeq = 0
        tiles[idx].inflightLossy = false
        tiles[idx].lossyAckedHash = 0
        markCold(idx)
        return true
    }

    /// Drops the in-flight slot (the viewer will LWW-block that send, e.g.
    /// under a SCROLL); `onlyIfSeq` limits it to one batch's send.
    @inline(__always)
    mutating func clearInflight(_ idx: Int, onlyIfSeq seq: UInt32? = nil) {
        if let seq, tiles[idx].inflightSeq != seq { return }
        tiles[idx].inflightHash = 0
        tiles[idx].inflightSeq = 0
        tiles[idx].inflightLossy = false
    }

    /// Records what the viewer is known to hold (0 = unknown), without
    /// scheduling anything — for callers that repair explicitly.
    @inline(__always)
    mutating func setAcked(_ idx: Int, hash: UInt64) {
        tiles[idx].ackedHash = hash
        if hash != 0 {
            tiles[idx].lossyAckedHash = 0
            clearLossyPending(idx)
            if !pendingRepaint[idx] {
                repaintPriority[idx] = Self.priorityDefault
            }
        }
    }

    /// Everything about the tile is forgotten (a video region now owns it).
    @inline(__always)
    mutating func forget(_ idx: Int) {
        tiles[idx] = Tile()
        clearLossyPending(idx)
        promoteRepaintToDefault(idx)
    }

    @inline(__always)
    private mutating func markLossyPending(_ idx: Int) {
        if !lossyPending[idx] {
            lossyPending[idx] = true
            lossyPendingCount += 1
        }
    }

    @inline(__always)
    private mutating func clearLossyPending(_ idx: Int) {
        if lossyPending[idx] {
            lossyPending[idx] = false
            lossyPendingCount -= 1
        }
    }

    /// Clears `lossyPending` once a persistent lossless video overlay (`GSC4` `q = 1`,
    /// `sb_non_exact == 0`) covers `idx` with a strictly newer LWW stamp than any pre-region
    /// lossy tile send, keeping `ackedHash == 0` so any later forced dissolve still repaints
    /// `ViewerEngine.canvas` (`INV-3`, `INV-8`).
    @inline(__always)
    mutating func clearLossyPendingForExactOverlay(_ idx: Int) {
        if tiles[idx].inflightLossy {
            clearInflight(idx)
        }
        tiles[idx].lossyAckedHash = 0
        clearLossyPending(idx)
    }

    /// The one way to declare "the viewer's copy of this tile is unknown":
    /// zero the ACKed hash (the tile re-qualifies as an absolute record and
    /// is scroll-unsafe until re-ACKed) AND schedule it. Zeroing alone is not
    /// enough — dirty rects only report tiles whose pixels change, so on a
    /// static screen (or with captures busy elsewhere) a cold tile nobody
    /// schedules stays stale on the viewer indefinitely.
    @inline(__always)
    mutating func markCold(_ idx: Int) {
        tiles[idx].ackedHash = 0
        scheduleRepaint(idx, priority: Self.priorityDefault)
    }

    @inline(__always)
    mutating func scheduleRepaint(_ idx: Int, priority: UInt8 = TileLedger.priorityDefault) {
        let p = min(priority, Self.priorityDefault)
        if !pendingRepaint[idx] {
            pendingRepaint[idx] = true
            pendingRepaintCount += 1
            repaintPriority[idx] = p
            adjustBucket(p, by: 1)
        } else {
            let old = repaintPriority[idx]
            if p > old {
                adjustBucket(old, by: -1)
                repaintPriority[idx] = p
                adjustBucket(p, by: 1)
            }
        }
    }

    @inline(__always)
    mutating func promoteRepaintToDefault(_ idx: Int) {
        if pendingRepaint[idx] {
            let old = repaintPriority[idx]
            if old < Self.priorityDefault {
                adjustBucket(old, by: -1)
                repaintPriority[idx] = Self.priorityDefault
                adjustBucket(Self.priorityDefault, by: 1)
            }
        } else {
            repaintPriority[idx] = Self.priorityDefault
        }
    }

    /// A tile that qualified but won't ship this tick (governor budget,
    /// batch cap): COLD (or already scheduled repaint) → pendingRepaint
    /// preserving its bucket priority, WARM → carry. Either way it
    /// re-volunteers next tick without needing a dirty rect.
    @inline(__always)
    mutating func deferTile(_ idx: Int) {
        if tiles[idx].ackedHash == 0 || pendingRepaint[idx] {
            if !pendingRepaint[idx] {
                let p = min(repaintPriority[idx], Self.priorityDefault)
                pendingRepaint[idx] = true
                pendingRepaintCount += 1
                repaintPriority[idx] = p
                adjustBucket(p, by: 1)
            }
        } else if !carry[idx] {
            carry[idx] = true
            carryCount += 1
        }
    }

    @inline(__always)
    func isPendingRepaint(_ idx: Int) -> Bool {
        pendingRepaint[idx]
    }

    @inline(__always)
    mutating func clearOwed(_ idx: Int) {
        if pendingRepaint[idx] {
            pendingRepaint[idx] = false
            pendingRepaintCount -= 1
            adjustBucket(repaintPriority[idx], by: -1)
        }
        if carry[idx] {
            carry[idx] = false
            carryCount -= 1
        }
    }

    /// Hands every owed tile to `volunteer` (carry first, then repaint) and
    /// clears both queues; returns how many were settle work (repaint).
    /// A carried tile that no longer differs from its ACKed copy simply
    /// fails to qualify and drops out.
    mutating func drainOwed(_ volunteer: (Int) -> Void) -> Int {
        if carryCount > 0 {
            for i in 0..<carry.count where carry[i] {
                carry[i] = false
                volunteer(i)
            }
            carryCount = 0
        }
        let settleWork = pendingRepaintCount
        if settleWork > 0 {
            for i in 0..<pendingRepaint.count where pendingRepaint[i] {
                pendingRepaint[i] = false
                repaintPriority[i] = Self.priorityDefault
                volunteer(i)
            }
            pendingRepaintCount = 0
            bucket0 = 0
            bucket1 = 0
            bucket2 = 0
            bucket3 = 0
            bucket4 = 0
        }
        return settleWork
    }

    /// Removes up to `limit` owed tile indices into `volunteer`, starting at
    /// `rotor` and wrapping across `0..<tiles.count` (`carry` first, then
    /// `pendingRepaint`). Tiles matching `skip` stay untouched in their queues
    /// (e.g. already handled or deferred in pass 0 this tick); tiles matching
    /// `drop` are cleared without counting toward `limit` (e.g. held by an
    /// active video region). Returns `(popped, settlePopped, nextRotor)`.
    mutating func popOwed(
        limit: Int,
        from rotor: Int,
        skip: (Int) -> Bool,
        drop: (Int) -> Bool,
        into volunteer: (Int) -> Void
    ) -> (popped: Int, settlePopped: Int, nextRotor: Int) {
        let n = tiles.count
        guard n > 0, limit > 0, carryCount > 0 || pendingRepaintCount > 0 else {
            return (0, 0, rotor)
        }
        let start = rotor >= 0 && rotor < n ? rotor : 0
        var popped = 0
        var settlePopped = 0
        var nextRotor = start

        func scanCarry(_ range: Range<Int>) {
            for i in range {
                if carryCount == 0 || popped >= limit { break }
                guard carry[i] else { continue }
                if skip(i) { continue }
                carry[i] = false
                carryCount -= 1
                let wasRepaint = pendingRepaint[i]
                if wasRepaint {
                    pendingRepaint[i] = false
                    pendingRepaintCount -= 1
                    adjustBucket(repaintPriority[i], by: -1)
                }
                if drop(i) { continue }
                if wasRepaint { settlePopped += 1 }
                volunteer(i)
                popped += 1
                nextRotor = i + 1 < n ? i + 1 : 0
            }
        }

        if carryCount > 0 {
            scanCarry(start..<n)
            if carryCount > 0 && popped < limit && start > 0 {
                scanCarry(0..<start)
            }
        }

        func scanRepaint(_ range: Range<Int>) {
            for i in range {
                if pendingRepaintCount == 0 || popped >= limit { break }
                guard pendingRepaint[i] else { continue }
                if skip(i) { continue }
                pendingRepaint[i] = false
                pendingRepaintCount -= 1
                adjustBucket(repaintPriority[i], by: -1)
                if drop(i) { continue }
                settlePopped += 1
                volunteer(i)
                popped += 1
                nextRotor = i + 1 < n ? i + 1 : 0
            }
        }

        if pendingRepaintCount > 0 && popped < limit {
            let pStart = popped > 0 ? nextRotor : start
            scanRepaint(pStart..<n)
            if pendingRepaintCount > 0 && popped < limit && pStart > 0 {
                scanRepaint(0..<pStart)
            }
        }

        return (popped, settlePopped, nextRotor)
    }

    /// Pops up to `limit` owed tiles (`carry` first, then `pendingRepaint`) in
    /// concentric Chebyshev rings `0...radius` around `(centerCol, centerRow)`
    /// for cursor-foveated lossless settle (§4.9). Zero heap allocations (`INV-7`).
    mutating func popOwedAround(
        col centerCol: Int,
        row centerRow: Int,
        cols: Int,
        rows: Int,
        radius: Int,
        limit: Int,
        skip: (Int) -> Bool,
        drop: (Int) -> Bool,
        into volunteer: (Int) -> Void
    ) -> (popped: Int, settlePopped: Int) {
        let n = tiles.count
        guard n > 0, cols > 0, rows > 0, cols * rows == n, limit > 0,
              carryCount > 0 || pendingRepaintCount > 0 else {
            return (0, 0)
        }
        let cc = min(max(0, centerCol), cols - 1)
        let cr = min(max(0, centerRow), rows - 1)
        let maxR = max(0, radius)
        var popped = 0
        var settlePopped = 0

        func visitRing(_ r: Int, carryPass: Bool) {
            let r0 = max(0, cr - r)
            let r1 = min(rows - 1, cr + r)
            let c0 = max(0, cc - r)
            let c1 = min(cols - 1, cc + r)
            for row in r0...r1 {
                if popped >= limit || (carryPass ? carryCount == 0 : pendingRepaintCount == 0) { return }
                for col in c0...c1 {
                    if popped >= limit || (carryPass ? carryCount == 0 : pendingRepaintCount == 0) { return }
                    if r > 0 && abs(row - cr) != r && abs(col - cc) != r { continue }
                    let i = row * cols + col
                    if carryPass {
                        guard carry[i] else { continue }
                        if skip(i) { continue }
                        carry[i] = false
                        carryCount -= 1
                        let wasRepaint = pendingRepaint[i]
                        if wasRepaint {
                            pendingRepaint[i] = false
                            pendingRepaintCount -= 1
                            adjustBucket(repaintPriority[i], by: -1)
                        }
                        if drop(i) { continue }
                        if wasRepaint { settlePopped += 1 }
                        volunteer(i)
                        popped += 1
                    } else {
                        guard pendingRepaint[i] else { continue }
                        if skip(i) { continue }
                        pendingRepaint[i] = false
                        pendingRepaintCount -= 1
                        adjustBucket(repaintPriority[i], by: -1)
                        if drop(i) { continue }
                        settlePopped += 1
                        volunteer(i)
                        popped += 1
                    }
                }
            }
        }

        if carryCount > 0 {
            for r in 0...maxR {
                if carryCount == 0 || popped >= limit { break }
                visitRing(r, carryPass: true)
            }
        }
        if pendingRepaintCount > 0 && popped < limit {
            for r in 0...maxR {
                if pendingRepaintCount == 0 || popped >= limit { break }
                visitRing(r, carryPass: false)
            }
        }
        return (popped, settlePopped)
    }

    /// Pops up to `limit` warm `carry` tiles starting at `rotor` (`INV-7`: zero allocations).
    mutating func popCarry(
        limit: Int,
        from rotor: Int,
        skip: (Int) -> Bool,
        drop: (Int) -> Bool,
        into volunteer: (Int) -> Void
    ) -> (popped: Int, settlePopped: Int, nextRotor: Int) {
        let n = tiles.count
        guard n > 0, limit > 0, carryCount > 0 else { return (0, 0, rotor) }
        let start = rotor >= 0 && rotor < n ? rotor : 0
        var popped = 0
        var settlePopped = 0
        var nextRotor = start

        func scan(_ range: Range<Int>) {
            for i in range {
                if carryCount == 0 || popped >= limit { break }
                guard carry[i] else { continue }
                if skip(i) { continue }
                carry[i] = false
                carryCount -= 1
                let wasRepaint = pendingRepaint[i]
                if wasRepaint {
                    pendingRepaint[i] = false
                    pendingRepaintCount -= 1
                    adjustBucket(repaintPriority[i], by: -1)
                }
                if drop(i) { continue }
                if wasRepaint { settlePopped += 1 }
                volunteer(i)
                popped += 1
                nextRotor = i + 1 < n ? i + 1 : 0
            }
        }
        scan(start..<n)
        if carryCount > 0 && popped < limit && start > 0 {
            scan(0..<start)
        }
        return (popped, settlePopped, nextRotor)
    }

    /// Pops up to `limit` warm `carry` tiles in concentric Chebyshev rings around `(centerCol, centerRow)`.
    mutating func popCarryAround(
        col centerCol: Int,
        row centerRow: Int,
        cols: Int,
        rows: Int,
        radius: Int,
        limit: Int,
        skip: (Int) -> Bool,
        drop: (Int) -> Bool,
        into volunteer: (Int) -> Void
    ) -> (popped: Int, settlePopped: Int) {
        let n = tiles.count
        guard n > 0, cols > 0, rows > 0, cols * rows == n, limit > 0, carryCount > 0 else { return (0, 0) }
        let cc = min(max(0, centerCol), cols - 1)
        let cr = min(max(0, centerRow), rows - 1)
        let maxR = max(0, radius)
        var popped = 0
        var settlePopped = 0
        for r in 0...maxR {
            if carryCount == 0 || popped >= limit { break }
            let r0 = max(0, cr - r), r1 = min(rows - 1, cr + r)
            let c0 = max(0, cc - r), c1 = min(cols - 1, cc + r)
            for row in r0...r1 {
                if carryCount == 0 || popped >= limit { break }
                for col in c0...c1 {
                    if carryCount == 0 || popped >= limit { break }
                    if r > 0 && abs(row - cr) != r && abs(col - cc) != r { continue }
                    let i = row * cols + col
                    guard carry[i] else { continue }
                    if skip(i) { continue }
                    carry[i] = false
                    carryCount -= 1
                    let wasRepaint = pendingRepaint[i]
                    if wasRepaint {
                        pendingRepaint[i] = false
                        pendingRepaintCount -= 1
                        adjustBucket(repaintPriority[i], by: -1)
                    }
                    if drop(i) { continue }
                    if wasRepaint { settlePopped += 1 }
                    volunteer(i)
                    popped += 1
                }
            }
        }
        return (popped, settlePopped)
    }

    /// Pops up to `limit` `pendingRepaint` tiles belonging to `bucket` starting at `rotor`.
    mutating func popRepaint(
        bucket: UInt8,
        limit: Int,
        from rotor: Int,
        skip: (Int) -> Bool,
        drop: (Int) -> Bool,
        into volunteer: (Int) -> Void
    ) -> (popped: Int, nextRotor: Int) {
        let n = tiles.count
        guard n > 0, limit > 0, repaintBucketCount(bucket) > 0 else { return (0, rotor) }
        let start = rotor >= 0 && rotor < n ? rotor : 0
        var popped = 0
        var nextRotor = start

        func scan(_ range: Range<Int>) {
            for i in range {
                if repaintBucketCount(bucket) == 0 || popped >= limit { break }
                guard pendingRepaint[i], repaintPriority[i] == bucket else { continue }
                if skip(i) { continue }
                pendingRepaint[i] = false
                pendingRepaintCount -= 1
                adjustBucket(bucket, by: -1)
                if drop(i) { continue }
                volunteer(i)
                popped += 1
                nextRotor = i + 1 < n ? i + 1 : 0
            }
        }
        scan(start..<n)
        if repaintBucketCount(bucket) > 0 && popped < limit && start > 0 {
            scan(0..<start)
        }
        return (popped, nextRotor)
    }

    /// Pops up to `limit` `pendingRepaint` tiles belonging to `bucket` in concentric Chebyshev rings
    /// `0...radius` around `(centerCol, centerRow)` (`INV-7`: zero allocations).
    mutating func popRepaintAround(
        bucket: UInt8,
        col centerCol: Int,
        row centerRow: Int,
        cols: Int,
        rows: Int,
        radius: Int,
        limit: Int,
        skip: (Int) -> Bool,
        drop: (Int) -> Bool,
        into volunteer: (Int) -> Void
    ) -> Int {
        let n = tiles.count
        guard n > 0, cols > 0, rows > 0, cols * rows == n, limit > 0,
              repaintBucketCount(bucket) > 0 else { return 0 }
        let cc = min(max(0, centerCol), cols - 1)
        let cr = min(max(0, centerRow), rows - 1)
        let maxR = max(0, radius)
        var popped = 0
        for r in 0...maxR {
            if repaintBucketCount(bucket) == 0 || popped >= limit { break }
            let r0 = max(0, cr - r), r1 = min(rows - 1, cr + r)
            let c0 = max(0, cc - r), c1 = min(cols - 1, cc + r)
            for row in r0...r1 {
                if repaintBucketCount(bucket) == 0 || popped >= limit { break }
                for col in c0...c1 {
                    if repaintBucketCount(bucket) == 0 || popped >= limit { break }
                    if r > 0 && abs(row - cr) != r && abs(col - cc) != r { continue }
                    let i = row * cols + col
                    guard pendingRepaint[i], repaintPriority[i] == bucket else { continue }
                    if skip(i) { continue }
                    pendingRepaint[i] = false
                    pendingRepaintCount -= 1
                    adjustBucket(bucket, by: -1)
                    if drop(i) { continue }
                    volunteer(i)
                    popped += 1
                }
            }
        }
        return popped
    }

    /// Counts remaining owed tiles (excluding `skip`, clearing `drop`) without
    /// hashing them, and returns the first remaining tile index at or after
    /// `rotor` (wrapping, `carry` before highest-priority `pendingRepaint` bucket)
    /// so the admission rotor resumes cleanly on the next tick.
    mutating func countRemainingOwed(
        from rotor: Int,
        skip: (Int) -> Bool,
        drop: (Int) -> Bool
    ) -> (count: Int, firstIndex: Int) {
        let n = tiles.count
        guard n > 0, carryCount > 0 || pendingRepaintCount > 0 else { return (0, -1) }
        let start = rotor >= 0 && rotor < n ? rotor : 0
        var count = 0
        var firstCarry = -1
        var firstTop = -1
        var firstAny = -1
        let topBucket = highestNonEmptyRepaintBucket

        func countCarry(_ range: Range<Int>) {
            for i in range where carry[i] {
                if skip(i) { continue }
                if drop(i) {
                    clearOwed(i)
                    continue
                }
                if firstCarry < 0 { firstCarry = i }
                count += 1
            }
        }
        if carryCount > 0 {
            countCarry(start..<n)
            if carryCount > 0 && start > 0 { countCarry(0..<start) }
        }

        func countRepaint(_ range: Range<Int>) {
            for i in range where pendingRepaint[i] {
                if skip(i) { continue }
                if drop(i) {
                    clearOwed(i)
                    continue
                }
                if carry[i] { continue }
                if firstAny < 0 { firstAny = i }
                if firstTop < 0 && repaintPriority[i] == topBucket { firstTop = i }
                count += 1
            }
        }
        if pendingRepaintCount > 0 {
            countRepaint(start..<n)
            if pendingRepaintCount > 0 && start > 0 { countRepaint(0..<start) }
        }

        let first = firstCarry >= 0 ? firstCarry : (firstTop >= 0 ? firstTop : firstAny)
        return (count, first)
    }
}
