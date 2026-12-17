/// §4.2 — what the host knows about each tile of the viewer's canvas, and
/// the tiles owed a send that dirty rects won't volunteer. Flat arrays
/// indexed by tile. Every transition that INV-9 guards goes through a named
/// operation here: a send overwrites the tile's one in-flight slot, and an
/// ACK or timeout for an older send is ignored.
///
/// Stored inline in `HostEngine` and confined to its encode queue.
struct TileLedger {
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
    private(set) var pendingRepaintCount = 0
    // Governor-deferred WARM tiles (changed vs ACKed, budget exhausted).
    // Dirty rects only report a tile when it changes again, so a tile that
    // changed once and was deferred would strand stale while captures stay
    // active elsewhere (the quiet-gap full scan never fires). Re-volunteered
    // like pendingRepaint, but deliberately NOT settle work — churn
    // overload is not a settle drain.
    private var carry: ContiguousArray<Bool>
    private(set) var carryCount = 0
    var hasOwed: Bool { carryCount > 0 || pendingRepaintCount > 0 }
    // Tiles whose latest viewer paint is (or may be) lossy (#121): owe an exact
    // lossless settle once the tile holds still (INV-8). Cleared only when an
    // exact lossless copy commits (ACK, keyframe, scroll promotion) or a video
    // region takes over.
    private(set) var lossyPending: ContiguousArray<Bool>
    private(set) var lossyPendingCount = 0

    init(count: Int) {
        tiles = ContiguousArray(repeating: Tile(), count: count)
        pendingRepaint = ContiguousArray(repeating: false, count: count)
        carry = ContiguousArray(repeating: false, count: count)
        lossyPending = ContiguousArray(repeating: false, count: count)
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
        }
    }

    /// Everything about the tile is forgotten (a video region now owns it).
    @inline(__always)
    mutating func forget(_ idx: Int) {
        tiles[idx] = Tile()
        clearLossyPending(idx)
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

    /// The one way to declare "the viewer's copy of this tile is unknown":
    /// zero the ACKed hash (the tile re-qualifies as an absolute record and
    /// is scroll-unsafe until re-ACKed) AND schedule it. Zeroing alone is not
    /// enough — dirty rects only report tiles whose pixels change, so on a
    /// static screen (or with captures busy elsewhere) a cold tile nobody
    /// schedules stays stale on the viewer indefinitely.
    @inline(__always)
    mutating func markCold(_ idx: Int) {
        tiles[idx].ackedHash = 0
        scheduleRepaint(idx)
    }

    @inline(__always)
    mutating func scheduleRepaint(_ idx: Int) {
        if !pendingRepaint[idx] {
            pendingRepaint[idx] = true
            pendingRepaintCount += 1
        }
    }

    /// A tile that qualified but won't ship this tick (governor budget,
    /// batch cap): COLD → pendingRepaint (settle work), WARM → carry. Either
    /// way it re-volunteers next tick without needing a dirty rect.
    @inline(__always)
    mutating func deferTile(_ idx: Int) {
        if tiles[idx].ackedHash == 0 {
            scheduleRepaint(idx)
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
                volunteer(i)
            }
            pendingRepaintCount = 0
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

    /// Counts remaining owed tiles (excluding `skip`, clearing `drop`) without
    /// hashing them, and returns the first remaining tile index at or after
    /// `rotor` (wrapping, `carry` before `pendingRepaint`) so the admission
    /// rotor resumes cleanly on the next tick.
    mutating func countRemainingOwed(
        from rotor: Int,
        skip: (Int) -> Bool,
        drop: (Int) -> Bool
    ) -> (count: Int, firstIndex: Int) {
        let n = tiles.count
        guard n > 0, carryCount > 0 || pendingRepaintCount > 0 else { return (0, -1) }
        let start = rotor >= 0 && rotor < n ? rotor : 0
        var count = 0
        var first = -1

        func countCarry(_ range: Range<Int>) {
            for i in range where carry[i] {
                if skip(i) { continue }
                if drop(i) {
                    clearOwed(i)
                    continue
                }
                if first < 0 { first = i }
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
                if first < 0 { first = i }
                count += 1
            }
        }
        if pendingRepaintCount > 0 {
            countRepaint(start..<n)
            if pendingRepaintCount > 0 && start > 0 { countRepaint(0..<start) }
        }

        return (count, first)
    }
}
