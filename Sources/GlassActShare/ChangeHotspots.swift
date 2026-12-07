public import GlassActCore

/// Where the screen changes: SCK dirty rects over a status interval,
/// tallied by tile-aligned box, so a status line can say "the 128×64 box at
/// (2752,40) changed 60 times" — a clock, a spinner, a blinking caret —
/// instead of leaving an idle session's traffic unexplained. Telemetry
/// only, off the pixel path (a few rects per frame). `encodeQueue` only.
public struct ChangeHotspots: Sendable {
    private var counts: [UInt64: Int] = [:]
    private var framesChanged = 0
    private var framesTotal = 0
    private var framesNoRects = 0
    private var verdicts: [String: Int] = [:]

    public init() {}

    public mutating func note(_ rects: [DirtyRect]?, verdict: FrameInfo.DirtyRectVerdict) {
        framesTotal += 1
        guard let rects else {
            framesNoRects += 1
            verdicts[verdict.rawValue, default: 0] += 1
            return
        }
        guard !rects.isEmpty else { return }
        framesChanged += 1
        for r in rects where r.width > 0 && r.height > 0 {
            let ts = TileGrid.tileSize
            let c0 = UInt64(max(0, r.x) / ts), r0 = UInt64(max(0, r.y) / ts)
            let c1 = UInt64(max(0, r.x + r.width - 1) / ts), r1 = UInt64(max(0, r.y + r.height - 1) / ts)
            counts[c0 | r0 << 16 | c1 << 32 | r1 << 48, default: 0] += 1
        }
    }

    /// "changes 57/120 frames: 60× 128×64@2752,40 · 12× 64×64@320,1600" — the
    /// three most frequent boxes (canvas px) — then clears the tally.
    public mutating func summaryAndReset() -> String {
        defer {
            counts.removeAll(keepingCapacity: true)
            framesChanged = 0
            framesTotal = 0
            framesNoRects = 0
            verdicts.removeAll(keepingCapacity: true)
        }
        guard framesTotal > 0 else { return "changes: no frames" }
        let why = verdicts.sorted { $0.value > $1.value }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")
        if framesNoRects == framesTotal { return "changes: no dirty rects (\(why))" }
        let noRects = framesNoRects > 0 ? " · no-rect frames: \(why)" : ""
        guard framesChanged > 0 else { return "changes: none" + noRects }
        let ts = TileGrid.tileSize
        let top = counts.sorted { $0.value > $1.value }.prefix(3).map { key, n -> String in
            let c0 = Int(key & 0xFFFF), r0 = Int(key >> 16 & 0xFFFF)
            let c1 = Int(key >> 32 & 0xFFFF), r1 = Int(key >> 48 & 0xFFFF)
            return "\(n)× \((c1 - c0 + 1) * ts)×\((r1 - r0 + 1) * ts)@\(c0 * ts),\(r0 * ts)"
        }
        return "changes \(framesChanged)/\(framesTotal) frames: " + top.joined(separator: " · ") + noRects
    }
}
