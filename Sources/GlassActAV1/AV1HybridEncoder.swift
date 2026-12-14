public import AV1Core
internal import AV1Encoder
internal import Foundation
internal import GlassActSync
public import Metal
internal import QuartzCore

/// av1gpu's AV1 intra encoder split between the GPU and the CPU (research):
/// the GPU's analysis and partition DP decide each block's size and luma
/// mode; the CPU decides chroma and runs the closed loop (exact prediction,
/// quantization, reconstruction) through av1core's writer, tiles on
/// parallel threads; the GPU chooses the loop-filter strengths and filters;
/// av1core writes the bitstream.
///
/// The closed loop is a chain of dependent blocks, which a CPU core runs far
/// faster than a GPU threadgroup does (BENCHMARKS.md, "Where the Metal AV1
/// encoder's time goes"); the analysis is wide and parallel, which suits the
/// GPU. A sequence overlaps picture i + 1's analysis with picture i's CPU work.
///
/// Confined to its caller's queue, like the engines of the pixel path (§8.8).
///
/// ## Deviations
/// - The CPU's chroma decisions and quantization hook are av1gpu's CPU
///   reference engine's (AV1Encoder/src/hybrid.cpp), not its GPU closed
///   loop's: about 3–4 % more bytes than AV1MetalEncoder.encode at equal
///   SSIMULACRA2.
/// - Buffers and threads are made per picture; the record and the source
///   keep their capacity.
public final class AV1HybridEncoder: @unchecked Sendable {
    public enum Failure: Error, CustomStringConvertible {
        case encode(String)

        public var description: String {
            switch self { case let .encode(m): m }
        }
    }

    /// One 8-bit 4:2:0 picture, tightly packed: Y width × height, U and V
    /// half that each way, rounded up. Or, with `chroma444`, a 4:4:4 one: U and
    /// V width × height too.
    /// Ref-counted shared `MTLBuffer` plane backing for zero-copy `Picture` handoff:
    /// readable directly on CPU (`copyFinder`, `closedLoop`) via `.contents()`, bound
    /// directly as `AV1MetalEncoder` `image.src` with zero upload copy when dimensions
    /// are 64×64-aligned (5K, 4K, QHD), and returned to the caller's pool in `deinit`
    /// only once every CPU and GPU reader has released its strong reference.
    public final class PooledPlanes: @unchecked Sendable {
        public let yBuf: any MTLBuffer
        public let uBuf: any MTLBuffer
        public let vBuf: any MTLBuffer
        public let yLen: Int
        public let uLen: Int
        public let vLen: Int
        public let bitDepth: Int
        public let frameID: UInt64
        private let onDeinit: (@Sendable (any MTLBuffer, any MTLBuffer, any MTLBuffer, UInt64) -> Void)?

        public init(yBuf: any MTLBuffer, uBuf: any MTLBuffer, vBuf: any MTLBuffer,
                    yLen: Int, uLen: Int, vLen: Int, bitDepth: Int = 8, frameID: UInt64,
                    onDeinit: (@Sendable (any MTLBuffer, any MTLBuffer, any MTLBuffer, UInt64) -> Void)? = nil) {
            self.yBuf = yBuf; self.uBuf = uBuf; self.vBuf = vBuf
            self.yLen = yLen; self.uLen = uLen; self.vLen = vLen
            self.bitDepth = bitDepth
            self.frameID = frameID
            self.onDeinit = onDeinit
        }

        deinit {
            onDeinit?(yBuf, uBuf, vBuf, frameID)
        }

        @inline(__always)
        var yBufferPointer: UnsafeBufferPointer<UInt8> {
            UnsafeBufferPointer(start: yBuf.contents().assumingMemoryBound(to: UInt8.self), count: yLen)
        }
        @inline(__always)
        var uBufferPointer: UnsafeBufferPointer<UInt8> {
            UnsafeBufferPointer(start: uBuf.contents().assumingMemoryBound(to: UInt8.self), count: uLen)
        }
        @inline(__always)
        var vBufferPointer: UnsafeBufferPointer<UInt8> {
            UnsafeBufferPointer(start: vBuf.contents().assumingMemoryBound(to: UInt8.self), count: vLen)
        }
        @inline(__always)
        var yBufferPointer16: UnsafeBufferPointer<UInt16> {
            UnsafeBufferPointer(start: yBuf.contents().assumingMemoryBound(to: UInt16.self), count: yLen)
        }
        @inline(__always)
        var uBufferPointer16: UnsafeBufferPointer<UInt16> {
            UnsafeBufferPointer(start: uBuf.contents().assumingMemoryBound(to: UInt16.self), count: uLen)
        }
        @inline(__always)
        var vBufferPointer16: UnsafeBufferPointer<UInt16> {
            UnsafeBufferPointer(start: vBuf.contents().assumingMemoryBound(to: UInt16.self), count: vLen)
        }
    }

    public struct Picture: Sendable {
        public var y: [UInt8] { didSet { id = Self.newID() } }
        public var u: [UInt8] { didSet { id = Self.newID() } }
        public var v: [UInt8] { didSet { id = Self.newID() } }
        /// 10-bit planes (0..=1023 samples in `UInt16`, tightly packed; empty for 8-bit or pooled).
        public var y16: [UInt16] { didSet { id = Self.newID() } }
        public var u16: [UInt16] { didSet { id = Self.newID() } }
        public var v16: [UInt16] { didSet { id = Self.newID() } }
        /// Sample bit depth: 8 (default) or 10 (Main Profile 4:2:0).
        public var bitDepth: Int { didSet { id = Self.newID() } }
        @inline(__always)
        public var is10Bit: Bool { bitDepth == 10 }
        /// Optional pooled shared `MTLBuffer` backing (`init(pooled:...)`); when non-nil,
        /// `withY` / `withU` / `withV` (or `withY16` / `withU16` / `withV16`) read straight from the shared buffers with zero copy.
        public let pooled: PooledPlanes?
        public var width: Int { didSet { id = Self.newID() } }
        public var height: Int { didSet { id = Self.newID() } }
        /// This picture's samples, among every picture's: a new one whenever its planes or size
        /// change (copies share it). The padded source copy knows by it which picture a pooled
        /// buffer holds (`AV1MetalEncoder.SourceChange`).
        public private(set) var id: UInt64
        private static let ids = Atomic<UInt64>(0)
        public static func newID() -> UInt64 { ids.add(1, ordering: .relaxed).newValue }
        /// The chroma planes are full size: the picture is coded 4:4:4 (AV1's High profile), and its
        /// decoded planes (`Frame.planes`) are full size too. In a stream with `interFrames` every
        /// picture after the first of a chroma format is an inter frame as 4:2:0's are, and a change
        /// of format, as of size, is a key frame. The GPU's analysis decides the partition, luma
        /// and chroma modes and motion from a 4:2:0 copy of the chroma (2×2 means; inter frames'
        /// against the picture before's copy); the closed loop codes every plane from the real
        /// ones, its inter blocks predicting from full-size references (with `gpuDecides` off it
        /// decides chroma itself, on the real planes). In a stream the GPU's post-filters and their
        /// search filter it as 4:2:0's, on its full-size planes; coded alone (a tile) it has none.
        public var chroma444: Bool { didSet { id = Self.newID() } }
        /// What changed since the picture submitted before it, as the caller knows it (the Host's
        /// own comparison of the frames it converted): per 64×64, raster (`(width + 63) / 64` a
        /// row), 0 where this picture equals that one in every sample of every plane, nonzero
        /// where it may differ. The copy finder then compares only the 64×64s marked. nil, or
        /// another count, isn't known: it compares them all. A 64×64 marked 0 that differs is
        /// copied as unchanged (debug builds of the encoder check them all and stop).
        public var changed: [UInt8]?

        public init(y: [UInt8], u: [UInt8], v: [UInt8], width: Int, height: Int, chroma444: Bool = false,
                    changed: [UInt8]? = nil) {
            self.y = y
            self.u = u
            self.v = v
            self.y16 = []
            self.u16 = []
            self.v16 = []
            self.bitDepth = 8
            self.pooled = nil
            self.width = width
            self.height = height
            self.chroma444 = chroma444
            self.changed = changed
            id = Self.newID()
        }

        public init(y16: [UInt16], u16: [UInt16], v16: [UInt16], width: Int, height: Int,
                    changed: [UInt8]? = nil) {
            self.y = []
            self.u = []
            self.v = []
            self.y16 = y16
            self.u16 = u16
            self.v16 = v16
            self.bitDepth = 10
            self.pooled = nil
            self.width = width
            self.height = height
            self.chroma444 = false
            self.changed = changed
            id = Self.newID()
        }

        public init(pooled: PooledPlanes, width: Int, height: Int, chroma444: Bool = false,
                    changed: [UInt8]? = nil) {
            self.y = []
            self.u = []
            self.v = []
            self.y16 = []
            self.u16 = []
            self.v16 = []
            self.bitDepth = pooled.bitDepth
            self.pooled = pooled
            self.width = width
            self.height = height
            self.chroma444 = chroma444
            self.changed = changed
            id = pooled.frameID
        }

        @inline(__always)
        public var yCount: Int { pooled?.yLen ?? (is10Bit ? y16.count : y.count) }
        @inline(__always)
        public var uCount: Int { pooled?.uLen ?? (is10Bit ? u16.count : u.count) }
        @inline(__always)
        public var vCount: Int { pooled?.vLen ?? (is10Bit ? v16.count : v.count) }

        @inline(__always)
        public func withY<R>(_ body: (UnsafeBufferPointer<UInt8>) throws -> R) rethrows -> R {
            if let pooled { return try withExtendedLifetime(pooled) { try body(pooled.yBufferPointer) } }
            return try y.withUnsafeBufferPointer(body)
        }
        @inline(__always)
        public func withU<R>(_ body: (UnsafeBufferPointer<UInt8>) throws -> R) rethrows -> R {
            if let pooled { return try withExtendedLifetime(pooled) { try body(pooled.uBufferPointer) } }
            return try u.withUnsafeBufferPointer(body)
        }
        @inline(__always)
        public func withV<R>(_ body: (UnsafeBufferPointer<UInt8>) throws -> R) rethrows -> R {
            if let pooled { return try withExtendedLifetime(pooled) { try body(pooled.vBufferPointer) } }
            return try v.withUnsafeBufferPointer(body)
        }
        @inline(__always)
        public func withY16<R>(_ body: (UnsafeBufferPointer<UInt16>) throws -> R) rethrows -> R {
            if let pooled { return try withExtendedLifetime(pooled) { try body(pooled.yBufferPointer16) } }
            return try y16.withUnsafeBufferPointer(body)
        }
        @inline(__always)
        public func withU16<R>(_ body: (UnsafeBufferPointer<UInt16>) throws -> R) rethrows -> R {
            if let pooled { return try withExtendedLifetime(pooled) { try body(pooled.uBufferPointer16) } }
            return try u16.withUnsafeBufferPointer(body)
        }
        @inline(__always)
        public func withV16<R>(_ body: (UnsafeBufferPointer<UInt16>) throws -> R) rethrows -> R {
            if let pooled { return try withExtendedLifetime(pooled) { try body(pooled.vBufferPointer16) } }
            return try v16.withUnsafeBufferPointer(body)
        }

        /// The chroma planes' width and height.
        var chromaSize: (width: Int, height: Int) {
            chroma444 ? (width, height) : ((width + 1) / 2, (height + 1) / 2)
        }

        /// Strided mean of `min(|p[r,c] - p[r,c-neighbor]|, |p[r,c] - p[r-neighbor,c]|)`:
        /// 2D spatial detail ignoring flat areas and straight horizontal/vertical UI edges.
        private static func minGradient(_ buf: UnsafeBufferPointer<UInt8>, width: Int, height: Int,
                                        rowStride: Int, colStride: Int, neighbor: Int = 1) -> Double {
            guard width > neighbor, height > neighbor, buf.count >= width * height, let base = buf.baseAddress else { return 0 }
            let rStep = height > neighbor + rowStride * 2 ? rowStride : 1
            let cStep = width > neighbor + colStride * 2 ? colStride : 1
            var sum = 0
            var count = 0
            let rowOff = neighbor * width
            var r = neighbor
            while r < height {
                let row = base + r * width
                let prev = row - rowOff
                var c = neighbor
                while c < width {
                    let v = Int(row[c])
                    let dx = abs(v - Int(row[c - neighbor]))
                    let dy = abs(v - Int(prev[c]))
                    sum &+= dx < dy ? dx : dy
                    count += 1
                    c += cStep
                }
                r += rStep
            }
            return count > 0 ? Double(sum) / Double(count) : 0
        }

        /// 10-bit `minGradient` on the 8-bit (`>> 2`) scale so `HybridRateController`'s complexity
        /// prior applies directly without rescaling.
        private static func minGradient16(_ buf: UnsafeBufferPointer<UInt16>, width: Int, height: Int,
                                          rowStride: Int, colStride: Int, neighbor: Int = 1) -> Double {
            guard width > neighbor, height > neighbor, buf.count >= width * height, let base = buf.baseAddress else { return 0 }
            let rStep = height > neighbor + rowStride * 2 ? rowStride : 1
            let cStep = width > neighbor + colStride * 2 ? colStride : 1
            var sum = 0
            var count = 0
            let rowOff = neighbor * width
            var r = neighbor
            while r < height {
                let row = base + r * width
                let prev = row - rowOff
                var c = neighbor
                while c < width {
                    let v = Int(row[c] >> 2)
                    let dx = abs(v - Int(row[c - neighbor] >> 2))
                    let dy = abs(v - Int(prev[c] >> 2))
                    sum &+= dx < dy ? dx : dy
                    count += 1
                    c += cStep
                }
                r += rStep
            }
            return count > 0 ? Double(sum) / Double(count) : 0
        }

        /// Spatial complexity for key-frame rate control (`HybridRateController`):
        /// `g_Y + 0.75 * (g_U + g_V)` on the strided 2D minimum gradient (~0.5 ms on 5K).
        public var keyComplexity: Double {
            let (cw, ch) = chromaSize
            if is10Bit {
                let gy = withY16 { Self.minGradient16($0, width: width, height: height, rowStride: 8, colStride: 2) }
                let gu = withU16 { Self.minGradient16($0, width: cw, height: ch, rowStride: 4, colStride: 2) }
                let gv = withV16 { Self.minGradient16($0, width: cw, height: ch, rowStride: 4, colStride: 2) }
                return gy + 0.75 * (gu + gv)
            }
            let gy = withY { Self.minGradient($0, width: width, height: height, rowStride: 8, colStride: 2) }
            // For 4:4:4 chroma, measure at neighbor distance 2 (same spatial scale as 4:2:0)
            // so the same prior applies on top of `defaultKey444`'s ratio.
            let cNeighbor = chroma444 ? 2 : 1
            let cRowStride = chroma444 ? 8 : 4
            let cColStride = chroma444 ? 4 : 2
            let gu = withU { Self.minGradient($0, width: cw, height: ch, rowStride: cRowStride, colStride: cColStride, neighbor: cNeighbor) }
            let gv = withV { Self.minGradient($0, width: cw, height: ch, rowStride: cRowStride, colStride: cColStride, neighbor: cNeighbor) }
            return gy + 0.75 * (gu + gv)
        }
    }

    /// Where a picture's time went: GPU time for the analysis and wall time
    /// for the rest, in seconds.
    public struct Timing: Sendable {
        public var analysis = 0.0, chroma = 0.0, closedLoop = 0.0, filters = 0.0, writer = 0.0
        /// The share of superblocks whose analysis was kept from the previous picture.
        public var kept = 0.0
        /// The share of tiles whose closed loop (and, mostly, bytes) were kept.
        public var keptTiles = 0.0
        /// The share of 64×64s filtered anew.
        public var filtered = 1.0
        /// The filters' GPU time (their command buffers').
        public var filtersGPU = 0.0
        /// Inter frames: the share of 64×64s copied from the GOLDEN_FRAME picture (`goldenFrames`).
        public var copiedGolden = 0.0
        /// Inter frames: GOLDEN_FRAME's long-term picture by use, as it was chosen (0: the most
        /// recently used or kept; `longTermReferences`), -1 with none.
        public var goldenRank = -1
        /// Inter frames: GOLDEN_FRAME's AV1 slot (0…7), -1 with none.
        public var goldenSlot = -1
        /// Inter frames: the share of 64×64s copied from the previous picture (unchanged or
        /// shifted), and of those at a shift; the time deciding them.
        public var copied = 0.0, shifted = 0.0, motion = 0.0
        /// Inter frames: the share of the picture in blocks the motion search predicts (with a residual).
        public var searched = 0.0
        /// Inter frames: whether the coded 64×64s were searched for motion (`searchesMotion`, and
        /// not skipped by `motionSkip`).
        public var searchedMotion = false
        /// Inter frames searched for motion: the share of the coded (not copied) 64×64s' area in
        /// blocks the analysis predicts by motion (`motionSkip`'s signal); -1 otherwise, or with
        /// nothing coded.
        public var motionFound = -1.0
        /// Key frames with `intraBlockCopy`: the share of the picture in blocks that copy the frame itself.
        public var intraCopied = 0.0
        /// From the picture's partition being ready to its bitstream.
        public var wall = 0.0
        /// The frame took `newPictureEffort` (an inter frame coding more than half its 64×64s).
        public var fast = false
        /// The frame's qindex (with `newPictureEffort`'s offset where it took it).
        public var qindex = 0
        /// An inter frame's whole-sample shifts the copy finder proposed to the motion search
        /// (rows that match the last picture's exactly, shifted; -1: no search).
        public var shiftCandidates = -1
        /// With `measuresLumaError`: the decoded picture's luma error against its source, the
        /// mean squared difference over every 8th row (-1: not measured).
        public var lumaMSE = -1.0
        public init() {}
    }

    /// An encoded picture.
    public struct Frame: Sendable {
        /// A temporal delimiter, the sequence header and the frame.
        public var obu: [UInt8]
        /// What a decoder outputs for it (cropped like `Picture`; empty for 10-bit).
        public var planes: [[UInt8]]
        /// What a decoder outputs for a 10-bit picture (0..=1023 samples, cropped like `Picture`; empty for 8-bit).
        public var planes16: [[UInt16]] = []
        /// The frame's parameters, with the loop-filter levels and CDEF presets chosen.
        public var params: av1g_frame_params
        public var timing: Timing
    }

    /// Explicit CICP color metadata written into AV1 sequence headers (`av1enc_hybrid_set_color`).
    public struct ColorDescription: Sendable, Equatable {
        public var primaries: UInt8
        public var transfer: UInt8
        public var matrix: UInt8
        public var fullRange: Bool
        public init(primaries: UInt8, transfer: UInt8, matrix: UInt8, fullRange: Bool) {
            (self.primaries, self.transfer, self.matrix, self.fullRange) = (primaries, transfer, matrix, fullRange)
        }
    }

    /// Explicit CICP color description for sequence headers; nil restores the legacy 8-bit default.
    public var colorDescription: ColorDescription? = nil {
        didSet {
            if let c = colorDescription {
                av1enc_hybrid_set_color(cpu, 1, c.primaries, c.transfer, c.matrix, c.fullRange ? 1 : 0)
            } else {
                av1enc_hybrid_set_color(cpu, 0, 0, 0, 0, 0)
            }
        }
    }

    let metal: AV1MetalEncoder
    let postfilter: AV1MetalPostfilter
    let cpu: OpaquePointer
    let motion: OpaquePointer
    /// The partition readers' (`read(_:of:after:)`, one at a time): their inter frames' motion applied.
    private let readerMotion: OpaquePointer
    private let copyFinder: CopyFinder

    /// The analysis's search effort; `turbo` by default.
    public var preset: AV1MetalEncoder.Preset {
        get { metal.preset }
        set { metal.preset = newValue }
    }

    /// Research: the shapes the analysis tries (GpParams.shapeMask bits), in place of the preset's
    /// (set after `preset`, which resets it).
    public var shapeMask: Int32 {
        get { metal.params.shapeMask }
        set { metal.params.shapeMask = newValue }
    }

    /// A 4:4:4 picture's palettes (luma and chroma, by cost; rust/av1 hybrid::palette) and, with
    /// them, analysis shapes of 8×8 and up: on (BENCHMARKS "the hybrid's 4:4:4 tiles against
    /// libaom's"). Its text and UI become palette blocks as libaom codes them, 8×8 and larger.
    /// Off: as 4:2:0 pictures are coded (`palette`'s setting, every shape). Not in a stream's fast
    /// pictures (`newPictureEffort`'s, mostly new): there they bought no bytes on video and cost a
    /// quarter of its frame rate (BENCHMARKS "4:4:4 inter frames").
    public var chroma444Palettes = true

    /// Research: a 4:4:4 picture of a stream is deblocked and CDEF-filtered on the CPU
    /// (`av1enc_hybrid_postfilter_cpu`), as `postfilters` says, not on the GPU (BENCHMARKS "4:4:4
    /// inter frames" has what they were worth and cost there).
    public var chroma444CPUFilters = false

    /// A 4:4:4 picture's chroma modes decided by the closed loop on the CPU, on the real planes
    /// (the reference engine's rule), not by the GPU's leaf kernel on the analysis's 4:2:0 copy
    /// (off). Against the GPU's decisions the CPU rule takes 2.1 % fewer bytes at equal quality on
    /// new screen pictures (the 5K rotation), about 5.2 % more on video and 0.0–0.5 % more on the other
    /// screens, for 1.7–35 ms of CPU a 5K picture (BENCHMARKS "the hybrid's 4:4:4 work on the GPU").
    public var chroma444CPUChroma = false

    /// The shapes a 4:4:4 picture's analysis leaves out with `chroma444Palettes`: 4×4, 4×8 and 8×4
    /// (GpParams.shapeMask bits 0–2), which a palette can't be. Out of whichever it would try: a key
    /// frame's preset's, an inter frame's (a mostly-new picture's fewer, `newPictureShapeMask`).
    static let chroma444RemovedShapes: Int32 = 0x7

    /// Uniform tiles, as log2 of the columns and rows (-1: the fewest legal).
    /// The CPU codes tiles on parallel threads, so pictures want many.
    public var tiling: (columnsLog2: Int, rowsLog2: Int) {
        get { metal.tiling }
        set { metal.tiling = newValue }
    }

    /// Decide chroma and the luma tx types on the GPU, up front and in parallel
    /// (`AV1MetalEncoder.decidesLeaves`), so the CPU's closed loop only
    /// quantizes and reconstructs; otherwise the CPU decides chroma and searches
    /// the tx types in the closed loop. On by default.
    public var gpuDecides: Bool {
        get { metal.decidesLeaves }
        set { metal.decidesLeaves = newValue }
    }

    /// Keep each superblock's analysis from the previous picture when the
    /// source it reads is unchanged (`AV1MetalEncoder.reusesAnalysis`): the
    /// same bytes, for a fraction of the GPU's work on screen content. On by
    /// default.
    public var reusesAnalysis: Bool {
        get { metal.reusesAnalysis }
        set {
            metal.reusesAnalysis = newValue
            av1enc_hybrid_set_reuse(cpu, newValue ? 1 : 0)
        }
    }

    /// Try the angle deltas of directional modes (on). Off is faster on
    /// moving content for a little more bytes.
    public var searchesAngleDeltas: Bool {
        get { metal.searchesAngleDeltas }
        set { metal.searchesAngleDeltas = newValue }
    }
    /// The learned pruning the encoder starts with: the shipped level, mode and
    /// chroma models (AV1PrunerWeights), eps 0.02 each, in pictures coding more
    /// than half their superblocks.
    public static let defaultLearnedPrune = AV1MetalEncoder.LearnedPrune(
        levelWeights: AV1PrunerWeights.cellV1, eps: 0.02, modeWeights: AV1PrunerWeights.modeV1, modeEps: 0.02,
        chromaWeights: AV1PrunerWeights.chromaV1, chromaEps: 0.02, overShare: 0.5)
    /// The closed loop searches luma tx types: intra blocks' and inter blocks'
    /// (on). Off: DCT_DCT, or the analysis's types where it searches them
    /// (`leafTxSearchPixels`).
    public var searchesTxTypes = true {
        didSet { av1enc_hybrid_set_tx_search(cpu, searchesTxTypes ? 1 : 0, searchesTxTypes ? 1 : 0) }
    }

    /// The closed loop's levels optimized by rate and distortion after the
    /// dead-zone quantizer (rust/av1 hybrid::rdoq; on), in tx blocks whose
    /// source spans at least `rdoqMinRange` values (BENCHMARKS "RDOQ").
    public var usesRDOQ = true {
        didSet { applyRDOQ() }
    }
    /// With `usesRDOQ`: the luma tx type search compares each type after RDOQ.
    public var rdoqInTrials = false {
        didSet { applyRDOQ() }
    }
    /// With `usesRDOQ`: the smallest span of source values (max - min) a tx
    /// block's RDOQ needs (0: every block). Flat gradients below it keep the
    /// quantizer's levels, which RDOQ would drop into bands.
    public var rdoqMinRange = 40 {
        didSet { applyRDOQ() }
    }
    /// With `usesRDOQ`: the fewest coefficients a tx block's RDOQ needs (0: every block). 17
    /// leaves the 4x4s their quantizer's levels: RDOQ there costs its share of the closed loop
    /// for no bytes (BENCHMARKS "RDOQ off on 4x4 tx blocks").
    public var rdoqMinCoefficients = 0 {
        didSet { applyRDOQ() }
    }

    private func applyRDOQ() {
        av1enc_hybrid_set_rdoq(cpu, usesRDOQ ? 1 : 0, rdoqInTrials ? 1 : 0, Int32(rdoqMinRange), Int32(rdoqMinCoefficients))
    }

    /// The learned tx type pruning's eps (rust/av1 hybrid::tx_model): the closed
    /// loop's luma tx search tries only the types it keeps. Nil: every type.
    public var txModelEps: Float? {
        didSet { av1enc_hybrid_set_tx_model(cpu, txModelEps ?? -1) }
    }

    /// The closed loop's luma tx type search measures each type's distortion in the transform
    /// domain and stops at DCT_DCT when that codes nothing (rust/av1 hybrid::quant; on: BD-neutral,
    /// BENCHMARKS). Off: the exact reconstruction's SSE, every type.
    public var quickTxTrials = true {
        didSet { av1enc_hybrid_set_quick_tx_trials(cpu, quickTxTrials ? 1 : 0) }
    }

    /// Intra blocks may be palette blocks (AV1 screen content tools: a few colours as the
    /// prediction, the residual coded on top), decided by cost before the closed loop (rust/av1
    /// hybrid::palette): luma, and in 4:4:4 pictures chroma too. Off by default; off, the stream is
    /// as without it (a 4:4:4 picture's are `chroma444Palettes`').
    public var palette = false {
        didSet { av1enc_hybrid_set_palette(cpu, palette ? 1 : 0) }
    }

    /// The palette decisions' totals since the encoder was made (`av1enc_hybrid_palette_stats`):
    /// pictures, eligible intra blocks, tried, palette blocks, eligible area, palette area,
    /// seconds, with GA_PALETTE_BITS set the written bits of all, intra and palette blocks,
    /// palette blocks past the picture's right or bottom edge, and chroma palettes (4:4:4).
    public var paletteStats: [Double] {
        var v = [Double](repeating: 0, count: 16)
        let n = Int(av1enc_hybrid_palette_stats(cpu, &v, Int32(v.count)))
        return Array(v.prefix(n))
    }

    /// The tx types the closed loop's luma search tries (bit t: AV1 tx type t; DCT_DCT always).
    /// By default `screenTxTypes`: DCT_DCT, IDTX, V_DCT and H_DCT, +0.1–0.5 % of new pictures'
    /// bytes for a cheaper closed loop (BENCHMARKS "the closed loop's tx types"; the owner's
    /// choice, 2026-11-03). `.max`: every type.
    public var txTypes: UInt32 = AV1HybridEncoder.screenTxTypes {
        didSet { av1enc_hybrid_set_tx_types(cpu, txTypes) }
    }
    public static let screenTxTypes: UInt32 = 0xE01

    /// See `AV1MetalEncoder.learnedPrune` (on: `defaultLearnedPrune`).
    public var learnedPrune: AV1MetalEncoder.LearnedPrune? {
        get { metal.learnedPrune }
        set { metal.learnedPrune = newValue }
    }
    /// See `AV1MetalEncoder.interGate` (2: BENCHMARKS "the inter gate").
    public var interGate: Float {
        get { metal.interGate }
        set { metal.interGate = newValue }
    }
    /// See `AV1MetalEncoder.learnedPruneMinSuperblocks`.
    public var learnedPruneMinSuperblocks: Int {
        get { metal.learnedPruneMinSuperblocks }
        set { metal.learnedPruneMinSuperblocks = newValue }
    }
    /// See `AV1MetalEncoder.angleDeltasUpToShare`.
    public var angleDeltasUpToShare: Double {
        get { metal.angleDeltasUpToShare }
        set { metal.angleDeltasUpToShare = newValue }
    }

    /// Skip 32×32-and-up analysis where the source is busy
    /// (`AV1MetalEncoder.busyBlockPrune`; 4 by default, 0 off, 1 faster).
    public var busyBlockPrune: Float {
        get { metal.busyBlockPrune }
        set { metal.busyBlockPrune = newValue }
    }

    /// The largest block whose luma tx type the GPU searches
    /// (`AV1MetalEncoder.leafTxSearchPixels`; 256 for every one). 0 by default: the
    /// closed loop searches every luma tx type itself and keeps none of these, so the
    /// search was only GPU time (4–8 ms a 5K key frame; BENCHMARKS.md).
    public var leafTxSearchPixels: Int {
        get { metal.leafTxSearchPixels }
        set { metal.leafTxSearchPixels = newValue }
    }

    /// Screen the angled chroma modes too (`AV1MetalEncoder.leafChromaAngledModes`; off).
    public var leafChromaAngledModes: Bool {
        get { metal.leafChromaAngledModes }
        set { metal.leafChromaAngledModes = newValue }
    }

    /// Code every picture after the first as an inter frame of one stream
    /// (off: each picture is a still key frame). A 64×64 whose source equals
    /// the previous picture's, unchanged or at a whole-sample shift (scrolling,
    /// a dragged window), becomes skip inter blocks that copy the previous
    /// decoded picture, which the deblocking leaves alone; the rest is coded as
    /// before, as intra blocks. Each inter frame references the one before it.
    public var interFrames = false

    /// Each picture's qindex per 64×64 superblock (raster, 1…255; given the
    /// picture and the frame's qindex), coded with delta-q: the GPU analysis
    /// weighs and the closed loop quantizes each superblock by its own. Nil, or
    /// a map of another size: the frame's qindex everywhere. Called once a
    /// picture, on the thread that sets its analysis up. Not with 128×128
    /// superblocks.
    public var sbQindex: (@Sendable (Picture, Int) -> [UInt8]?)?

    /// With `interFrames`: the stream's size, when its pictures are coded
    /// smaller (decisions.h "Reduced frames"). A decoder shows each frame scaled
    /// up to this size. Every picture of the stream must then be the same size:
    /// nothing here codes prediction from a reference of another size.
    public var streamSize: (width: Int, height: Int)?

    /// With `interFrames`: search the coded 64×64s for motion too (on). A block
    /// predicted from the previous picture at a vector, with a residual, takes the
    /// place of an intra one where it costs less. Off: copies only.
    public var searchesMotion = true

    /// With `searchesMotion`, in `encode(count:)`: an inter frame skips the motion search (codes
    /// as with `searchesMotion` off: copies only, whole samples) when the last
    /// `motionSkipLookback` frames that searched each found motion in less than `threshold` of
    /// what they coded (`Timing.motionFound`); after `recheckEvery - 1` skipped in a row, one
    /// searches again, so motion returning is seen. A frame's search is set up while the one
    /// before it is analyzed, so frame i decides from frames up to i - 2. After a key frame (or
    /// a size change) the first frames search. It saves the search's GPU time (the motion search
    /// and the inter candidates), and it trades bytes for it: at 0.2 re-checking every 8th frame,
    /// the frames after a switch from two screens in turn to scrolling images cost 2.5× (the
    /// skipped ones 665 KB against 100), and video after it +4–6 % (BENCHMARKS "the motion-search
    /// skip after a switch"). Nil (the default): every inter frame searches.
    public var motionSkip: (threshold: Double, recheckEvery: Int)?
    /// With `motionSkip`: how many frames that searched must all have found less than its
    /// threshold (2).
    public var motionSkipLookback = 2

    /// With `interFrames`: an inter frame starts from the CDFs its reference frame
    /// saved instead of the defaults (on), so a picture that hardly changed costs
    /// few bits. Loss-safe as long as the reference is a frame the decoder has.
    public var carriesCDFs = true

    /// With `interFrames`: 128×128 superblocks (on), so that four copied 64×64s at one
    /// shift are one block. The GPU's analysis stays 64×64; the stream's sequence header
    /// says 128, for every frame.
    public var largeSuperblocks = true

    /// With `interFrames`: inter frames carry no sequence header (on); the key frame's
    /// applies.
    public var omitsSequenceHeaders = true

    /// Whether a frame comes with its decoded picture (`Frame.planes`; on). Off saves copying
    /// it out of the GPU's buffers every picture (22 MB at 5K): an encoder for a decoder
    /// elsewhere doesn't need it, and its inter frames reference the GPU's copy.
    public var returnsPlanes = true

    /// Inter frames search no intra modes for a block whose motion-compensated residual
    /// quantizes to nothing (on): libaom realtime's rule, a third more speed on moving content.
    public var interSkipsIntra: Bool {
        get { metal.interSkipsIntra }
        set { metal.interSkipsIntra = newValue }
    }

    /// Inter frames' analysis effort (nil: `preset`'s).
    public var interPreset: AV1MetalEncoder.Preset? {
        get { metal.interPreset }
        set { metal.interPreset = newValue }
    }
    /// Squares only (GpParams.shapeMask bits 4x4, 8x8, 16x16, 32x32, 64x64) where most of an inter
    /// frame is new: +1.6 % of such a picture's bytes for ~17 ms less GPU at 5K (BENCHMARKS "what
    /// buys speed on a picture of new content"; the owner's choice, 2026-11-03).
    public static let defaultNewPictureShapeMask: Int32 = 0x1249
    /// See `AV1MetalEncoder.newPictureShapeMask` (nil: off; default `defaultNewPictureShapeMask`).
    public var newPictureShapeMask: Int32? {
        get { metal.newPictureShapeMask }
        set { metal.newPictureShapeMask = newValue }
    }

    /// A mostly-new picture coded fast, paying in quality rather than in bytes (BENCHMARKS "a
    /// mostly-new picture coded fast"): an inter frame coding more than half its 64×64s
    /// (`AV1MetalEncoder.interGateOverShare`: the share `newPictureShapeMask` and the inter gate
    /// follow) takes these levers, each in place of the encoder's own setting for that picture,
    /// and is coded at qindex + `qindexDelta`, so that it spends no more bytes than the default
    /// would have. Glass Act settles static content to lossless tiles after the video layer, so
    /// such a picture arriving a little soft is repaired within moments; its time is what's dear.
    /// Key frames and the other inter frames are coded as without it. Nil: off.
    public struct NewPictureEffort: Sendable, Equatable {
        /// The picture's qindex against the stream's (positive: coarser), clamped to 1…255.
        public var qindexDelta = 0
        /// Search the coded 64×64s for motion (false: copies only, as `searchesMotion` off), in the
        /// first `motionlessRun` mostly-new pictures in a row. A switch's picture is new against
        /// the last (its search finds 0–2 % of it: BENCHMARKS), but a run of mostly-new pictures is
        /// motion (video, scrolling new images: 25–97 %), which only the search finds: without it
        /// a scroll of new images costs 2.5× (BENCHMARKS "the motion-search skip after a switch").
        public var searchesMotion = true
        /// See `searchesMotion` (1: a run's first picture alone).
        public var motionlessRun = 1
        /// With `searchesMotion` false: only where the copy finder proposed no shift (true). A
        /// scroll's rows match the last picture's at a shift, which a switch's don't: the start of a
        /// scroll of new images is a mostly-new picture after quiet ones too, and without its
        /// search it costs 13–35× its bytes (BENCHMARKS "a mostly-new picture coded fast").
        public var motionlessNeedsNoShifts = true
        /// The closed loop's luma tx type search (false: DCT_DCT, as `searchesTxTypes` off).
        public var searchesTxTypes = true
        /// RDOQ (false: the dead-zone quantizer's levels, as `usesRDOQ` off).
        public var usesRDOQ = true
        /// With `usesRDOQ`: the fewest coefficients a tx block's RDOQ needs (nil: `rdoqMinCoefficients`).
        public var rdoqMinCoefficients: Int?
        /// The analysis's shapes, learned pruning's level and mode eps (nil: the encoder's).
        public var analysis = AV1MetalEncoder.NewPictureAnalysis()
        /// CDEF (false: none in this picture, its search skipped; deblocking stays).
        public var cdef = true
        /// Only the first this many mostly-new pictures in a row (nil: every one). A screen switch
        /// is one mostly-new picture after quiet ones, which the next pictures copy and the tiles
        /// settle; video or scrolling new images make every picture mostly new, and their softness
        /// would last as long as the motion does.
        public var runLimit: Int?
        /// Only in pictures of at least this many 64×64s (0: any size). The mode buys speed with
        /// quality, and a small picture has the speed already: at 2900 wide (1,196 64×64s) video
        /// runs at twice 60 a second without it, and with it needs 15–25 % more bytes for its
        /// quality (BENCHMARKS "real streams at 2900").
        public var minSuperblocks = 0
        /// From the `runShapesAfter + 1`th mostly-new picture in a row: the analysis's shapes
        /// (GpParams.shapeMask bits) in place of `analysis`'s (nil: the same in every picture of a
        /// run). A switch of screens is one mostly-new picture, whose text the small shapes code;
        /// video makes every picture mostly new, and there they hardly ever win.
        public var runShapeMask: Int32?
        /// See `runShapeMask`.
        public var runShapesAfter = 1
        /// From the `runShapesAfter + 1`th mostly-new picture in a row, as `runShapeMask`: the
        /// learned pruning's mode eps in place of `analysis`'s (nil: the same in every picture of a
        /// run). Looser, the analysis screens fewer luma modes. On screens' text that costs bytes
        /// (a switch's picture), on video and maps it doesn't (BENCHMARKS "the learned mode pruning
        /// in runs of mostly-new pictures").
        public var runModeEps: Float?
        /// The encoder's default: level 1 in pictures larger than 4K (2,400 64×64s and up; 5K is
        /// 3,600, 4K UHD 2,040), where a mostly-new picture is what keeps a stream under 60 a second.
        /// From a run's fourth mostly-new picture on, no 4x4 or 8x8 shapes (`runShapeMask` 0x1240):
        /// on 60 fps video ~4 ms of the GPU's analysis for the same bytes, on maps zooming +0.8 %
        /// bytes and −0.08 dB while they move; from the third, a rotation of text screens loses
        /// 0.93 dB (BENCHMARKS "the small shapes in runs of mostly-new pictures"). From there too,
        /// the learned pruning's mode eps 0.60 (`runModeEps`): on 60 fps video ~2.5 ms of the GPU's
        /// analysis, on a movie ~1.5, for the same or fewer bytes at their quality (BENCHMARKS "the
        /// learned mode pruning in runs of mostly-new pictures").
        public static var standard: NewPictureEffort {
            var e = level(1)!
            e.minSuperblocks = 2400
            (e.runShapeMask, e.runShapesAfter, e.runModeEps) = (0x1240, 3, 0.60)
            return e
        }
        /// The measured levels (nil above the last; 0 changes nothing), each with the qindex offset
        /// that holds the default's bytes (BENCHMARKS "a mostly-new picture coded fast"):
        /// 1. the levers whose bytes don't depend on the content: learned pruning looser (levels
        ///    eps 0.05, modes 0.10), no RDOQ, no CDEF; +7, the offset at which no content measured
        ///    costs more bytes than without the mode (−0.8 to −6.8 %; at +3 the bytes are the
        ///    default's on average but up to +3.8 % on scrolling images). Not whole-sample motion:
        ///    free on 5K pictures at their own size, but scrolling images scaled cost 3.4× without
        ///    quarter samples. The encoder's default.
        /// 2. and no motion search where no shift is proposed: the GPU's largest cut, but on a switch
        ///    between screens of the same kind (two text screens) the search finds a sixth of the
        ///    picture and the picture costs a quarter more; +4.
        /// 3. and no luma tx type search: the closed loop's largest cut, whose bytes depend on the
        ///    content (screen text +11 %, video +2 %); +10.
        public static func level(_ n: Int) -> NewPictureEffort? {
            let cheap = AV1MetalEncoder.NewPictureAnalysis(eps: 0.05, modeEps: 0.10)
            var e = NewPictureEffort(qindexDelta: 7, usesRDOQ: false, analysis: cheap)
            e.cdef = false
            switch n {
            case 0: return NewPictureEffort()
            case 1: return e
            case 2:
                (e.qindexDelta, e.searchesMotion) = (4, false)
                return e
            case 3:
                (e.qindexDelta, e.searchesMotion, e.searchesTxTypes) = (10, false, false)
                return e
            default: return nil
            }
        }
        public init(qindexDelta: Int = 0, searchesMotion: Bool = true, searchesTxTypes: Bool = true, usesRDOQ: Bool = true,
                    rdoqMinCoefficients: Int? = nil, analysis: AV1MetalEncoder.NewPictureAnalysis = .init()) {
            (self.qindexDelta, self.searchesMotion, self.searchesTxTypes) = (qindexDelta, searchesMotion, searchesTxTypes)
            (self.usesRDOQ, self.rdoqMinCoefficients, self.analysis) = (usesRDOQ, rdoqMinCoefficients, analysis)
        }
    }
    /// See `NewPictureEffort` (nil: off). By default level 1 on every mostly-new picture of a
    /// stream larger than 4K (`NewPictureEffort.standard`): the owner's order is speed and bytes
    /// first, quality where it can give (the tiles settle a still screen to lossless; a video's
    /// softness lasts while it plays: `runLimit` would spare it), and only where the speed is
    /// needed.
    public var newPictureEffort: NewPictureEffort? = .standard

    /// Per-picture effort profile for live adaptive encoding (`HybridRegionEncoder`, `submit(_:…effort:)`):
    /// overrides the encoder's default effort cutoffs and key-frame effort for one picture without
    /// mutating shared encoder properties mid-stream.
    public struct EffortProfile: Sendable, Equatable {
        /// Fast key-frame coding levers (nil: standard key-frame coding).
        public struct KeyEffort: Sendable, Equatable {
            /// Key-frame qindex offset against the base qindex (replacing `keyFrameQindexDelta`).
            public var qindexDelta: Int
            /// Analysis shapes and learned pruning epsilons.
            public var analysis: AV1MetalEncoder.NewPictureAnalysis
            public var usesRDOQ: Bool
            public var searchesTxTypes: Bool
            public var cdef: Bool

            public init(qindexDelta: Int = -8, analysis: AV1MetalEncoder.NewPictureAnalysis = .init(),
                        usesRDOQ: Bool = false, searchesTxTypes: Bool = true, cdef: Bool = false) {
                self.qindexDelta = qindexDelta
                self.analysis = analysis
                self.usesRDOQ = usesRDOQ
                self.searchesTxTypes = searchesTxTypes
                self.cdef = cdef
            }
        }

        /// Inter-frame fast effort (`NewPictureEffort`), replacing `newPictureEffort`.
        public var inter: NewPictureEffort?
        /// Coded-superblock share above which an inter frame takes `inter` effort and inter-gate/new-shape rules.
        public var interOverShare: Double
        /// Coded-superblock count at or above which an inter frame takes `inter` effort even below
        /// `interOverShare` (e.g. a 2304×1536 video/scroll window on a 3682×2380 screen).
        public var interMinCoded: Int?
        /// Angle-delta share ceiling (`AV1MetalEncoder.angleDeltasUpToShare`).
        public var angleDeltasUpToShare: Double
        /// Learned pruning superblock floor (`AV1MetalEncoder.learnedPruneMinSuperblocks`).
        public var learnedPruneMinSuperblocks: Int
        /// Fast key-frame effort (nil: standard key-frame coding).
        public var key: KeyEffort?

        public init(inter: NewPictureEffort?, interOverShare: Double = 0.5, interMinCoded: Int? = nil,
                    angleDeltasUpToShare: Double = 0.5, learnedPruneMinSuperblocks: Int = 900,
                    key: KeyEffort? = nil) {
            self.inter = inter
            self.interOverShare = interOverShare
            self.interMinCoded = interMinCoded
            self.angleDeltasUpToShare = angleDeltasUpToShare
            self.learnedPruneMinSuperblocks = learnedPruneMinSuperblocks
            self.key = key
        }

        /// Tier 1 (`.fast`): engages `NewPictureEffort` at any resolution (`minSuperblocks = 0`) and
        /// on sub-50 % active windows (`> 20 %` or `≥ 200` coded SBs), keeps learned pruning active
        /// down to 200 SBs (covering 1840×1190 and 720p), drops 4×4/8×8 and loosens mode pruning from
        /// the 2nd fast picture in a run, and uses fast square-only key frames without RDOQ/CDEF.
        public static var fast: EffortProfile {
            var e = NewPictureEffort.level(1)!
            e.minSuperblocks = 0
            e.analysis.shapeMask = AV1HybridEncoder.defaultNewPictureShapeMask
            e.runShapeMask = 0x1240
            e.runShapesAfter = 1
            e.runModeEps = 0.60
            let keyAnalysis = AV1MetalEncoder.NewPictureAnalysis(
                shapeMask: AV1HybridEncoder.defaultNewPictureShapeMask, eps: 0.05, modeEps: 0.10)
            let key = KeyEffort(qindexDelta: -8, analysis: keyAnalysis, usesRDOQ: false, searchesTxTypes: true, cdef: false)
            return EffortProfile(inter: e, interOverShare: 0.20, interMinCoded: 200,
                                 angleDeltasUpToShare: 0.20, learnedPruneMinSuperblocks: 200, key: key)
        }

        /// Tier 2 (`.fastest`): drops 4×4 on frame 1 (`0x1248`, keeping 8×8 for text/IntraBC) and
        /// drops 8×8 from the 2nd consecutive busy frame on (`0x1240`), loosens learned pruning
        /// (`eps 0.10`, `modeEps 0.60`), disables angle deltas and inter closed-loop luma tx-type
        /// search, and codes key frames at `0x1248` without RDOQ/CDEF.
        public static var fastest: EffortProfile {
            var e = NewPictureEffort.level(1)!
            e.minSuperblocks = 0
            e.qindexDelta = 12
            e.searchesTxTypes = false
            e.analysis = AV1MetalEncoder.NewPictureAnalysis(shapeMask: 0x1248, eps: 0.10, modeEps: 0.60)
            e.runShapeMask = 0x1240
            e.runShapesAfter = 1
            e.runModeEps = 0.60
            let keyAnalysis = AV1MetalEncoder.NewPictureAnalysis(shapeMask: 0x1248, eps: 0.10, modeEps: 0.40)
            let key = KeyEffort(qindexDelta: 0, analysis: keyAnalysis, usesRDOQ: false, searchesTxTypes: true, cdef: false)
            return EffortProfile(inter: e, interOverShare: 0.15, interMinCoded: 150,
                                 angleDeltasUpToShare: 0.0, learnedPruneMinSuperblocks: 200, key: key)
        }
    }

    /// Closed-loop and post-filter levers carried from `begin` to `finish` for one picture.
    private struct ClosedLoopEffort: Sendable {
        var searchesTxTypes: Bool
        var usesRDOQ: Bool
        var rdoqMinCoefficients: Int?
        var cdef: Bool
        var subpel: Bool?
    }

    /// Whether an inter frame with these copies takes `newPictureEffort`, given `run`: the
    /// mostly-new pictures in a row before it (counted here, in the stream's order).
    private func takesEffort(_ copies: inout Copies, run: inout Int, profile: EffortProfile? = nil) -> NewPictureEffort? {
        let activeEffort = profile != nil ? profile?.inter : newPictureEffort
        guard interFrames, let effort = activeEffort, let skip = copies.skip else {
            run = 0
            return nil
        }
        let codedCount = skip.count(where: { $0 == 0 })
        let shareLimit = profile?.interOverShare ?? metal.interGateOverShare
        let meetsShare = Double(codedCount) > shareLimit * Double(max(1, skip.count))
        let meetsCoded = profile?.interMinCoded.map({ codedCount >= $0 }) ?? false
        guard skip.count >= effort.minSuperblocks, meetsShare || meetsCoded else {
            run = 0
            return nil
        }
        run += 1
        guard effort.runLimit.map({ run <= $0 }) ?? true else { return nil }
        if !effort.searchesMotion && run <= effort.motionlessRun,
           !effort.motionlessNeedsNoShifts || copies.candidates?.isEmpty != false {
            copies.candidates = nil
        }
        return effort
    }

    /// The previous picture's decoded planes are the post-filter's buffers (not `previous.planes`).
    private var previousOnGPU = false

    /// The previous picture's decoded planes are the closed loop's own reconstruction (pointers and
    /// strides; not `previous.planes`): a 4:4:4 picture written without its planes (`returnsPlanes`
    /// off) and without filters. They stay where they are until the closed loop after the next
    /// one (the CPU state's reconstructions alternate), so the next picture's closed loop reads
    /// them in place, and its long-term copies are taken from them before that.
    private var previousInCPU: (planes: [UnsafePointer<UInt8>], strides: [Int])?

    /// Tests: in a stream, the picture with this index fails once its analysis is read, as one
    /// whose closed loop threw would (the stream's failure path: it and every picture after it
    /// fail, in order). Read as the stream starts.
    public var failingPicture: Int?

    /// Inter frames also copy from an older picture, GOLDEN_FRAME's: one of the long-term
    /// pictures (`longTermReferences`), each the last picture of a scene that a mostly new picture
    /// (most of whose 64×64s didn't copy the picture before it) left. Switching back to what was
    /// on the screen before (another app, a Space, a tab) copies it (on).
    public var goldenFrames = true

    /// With `goldenFrames`: how many long-term pictures inter frames keep, each in an AV1 slot of
    /// its own (1…7: the 8 slots less LAST_FRAME's). A mostly new picture keeps the one before
    /// it, the end of the scene it leaves, where it is (LAST_FRAME's slot), and goes itself into
    /// the slot of the long-term picture it returns to, if it does (it copied at least half of
    /// what it didn't copy from LAST_FRAME from GOLDEN_FRAME): an older state of its own scene,
    /// which it supersedes; else into a free slot, or the least recently used one's. So a scene
    /// left keeps only its newest state. Each inter frame's GOLDEN_FRAME is the long-term picture
    /// the most of its 64×64s not copying LAST_FRAME look like (a sample of their rows, at no
    /// shift; ties to the most recently used). With more than one, the key frame is the first
    /// (its scene's end replaces it). 1: GOLDEN_FRAME is the end of the last scene left, none
    /// before the first (the rule before there were more). Each costs a picture's source and
    /// decoded planes (3 bytes a pixel: 44 MB at 5K, 14 MB at 2900 × 1630). 4 by default: on four
    /// screens in turn, 2 saves 18 % of the bytes at equal RGB PSNR, 4 and 6 49 % (2900 px).
    public var longTermReferences = 4 {
        didSet { longTermReferences = min(7, max(1, longTermReferences)) }
    }
    /// With `interFrames`: the stream's key frames' qindex against the one `encode` is given
    /// (-16, the default; 0: the same; negative: finer). Everything a frame derives
    /// from its qindex follows its own: the analysis's lambda and learned pruning, the closed
    /// loop's quantizer and RDOQ, deblocking and CDEF. Clamped to 1…255 (a qindex of 0,
    /// lossless, stays 0). A key frame coded finer than the inter frames that copy from it for
    /// long passes its quality on to them (BENCHMARKS "libaom's lead at low rates"); the first
    /// inter frame after it analyzes all its 64×64s (the analysis kept is a picture's at one qindex).
    /// -16 keeps the key frame at 1.1–1.4× (its size is latency on a session's start or a repair)
    /// for 5–10 % fewer bytes over streams that return to it (BENCHMARKS "key frames at a finer
    /// qindex"). Pictures coded alone (no `interFrames`) take the qindex given: nothing copies them.
    public var keyFrameQindexDelta = -16

    /// A key frame's qindex, for frames at `qindex` (`keyFrameQindexDelta`, or `delta` when overridden).
    public func keyFrameQindex(_ qindex: Int, delta: Int? = nil) -> Int {
        let d = delta ?? keyFrameQindexDelta
        return qindex <= 0 || d == 0 || !interFrames ? qindex : min(255, max(1, qindex + d))
    }

    /// The long-term pictures' decoded planes (tight) by AV1 slot ([] where there's none), for the
    /// inter frames whose copies choose them.
    private var slotPlanes: [[[UInt8]]] = Array(repeating: [], count: 8)
    private var slotPlanes16: [[[UInt16]]] = Array(repeating: [], count: 8)

    /// The current stream's superblock size (set when it starts).
    private var streamSB128 = false

    /// The post-filters' output is the last picture's (false after a picture with intra block
    /// copies, which has none: the next one is filtered whole).
    private var filteredLast = true
    /// Pictures whose filters are done (or that have none), over the encoder's life: the
    /// analyses' gate (`AV1MetalEncoder.gate`) is raised to it as each one's are.
    private var filtersDone: UInt64 = 0
    /// A picture's filters are done (or it has none): analyses ordered behind them may start.
    private func filtered() {
        filtersDone += 1
        metal.openGate(filtersDone)
    }

    /// With `searchesMotion`: refine motion vectors to quarter samples (on). Scaled
    /// or animated content moves by fractions of a sample; captured scrolling and
    /// dragging at full size don't, and cost nothing more. Off: whole samples.
    public var searchesSubpelMotion: Bool {
        get { metal.searchesSubpelMotion }
        set { metal.searchesSubpelMotion = newValue }
    }

    /// The motion search seeded with the picture before's (`AV1MetalEncoder.motionSeed`; nil: off).
    /// On (`defaultMotionSeed`) in a run of mostly-new pictures.
    public var motionSeed: AV1MetalEncoder.MotionSeed? {
        get { metal.motionSeed }
        set { metal.motionSeed = newValue }
    }

    /// The last picture, for the next inter frame: its source, decoded
    /// output and per-64×64 decisions (copy, dx, dy).
    private var previous: (source: Picture, planes: [[UInt8]], planes16: [[UInt16]], motion: [Int32])?

    /// Key frames copy what repeats inside them (AV1 intra block copy; on): a block whose source
    /// appears where the decoder has it already (spec is_mv_valid: at least 256 samples back, in
    /// the tile) copies it, exactly or nearly (the residual coded). A frame with copies has no
    /// deblocking or CDEF, which the format turns off for it, so a key frame copies only where
    /// its exact copies cover enough of it (text at full size: at 5K, typing -20 %, cursor-drag
    /// -17 %, scroll -8 % BD-rate; photos and downscaled text don't copy).
    public var intraBlockCopy = true {
        didSet { av1enc_hybrid_set_intrabc(cpu, intraBlockCopy ? 1 : 0) }
    }

    /// Deblocking and CDEF (on). Off, the picture is the closed loop's
    /// reconstruction as is, and a tile decodes to the same samples alone
    /// as in its frame (the filters cross tile edges).
    public var postfilters = true

    /// CDEF where the GPU's filters run (on): off, every picture is deblocked alone (CDEF signalled
    /// but inactive, as libaom does at qindex 32 and under), as `newPictureEffort`'s are (the
    /// CPU's research filters, `chroma444CPUFilters`, too).
    public var usesCDEF = true

    /// Time the GPU's stages one by one (`AV1MetalEncoder.profilesStages`):
    /// for measurement, as it serializes them.
    public var profilesStages: Bool {
        get { metal.profilesStages }
        set { metal.profilesStages = newValue }
    }
    /// The analysis's 16x16, 32x32 and 64x64 forward DCTs run on the matrix units (`AV1MetalEncoder.analysisUsesMatrixUnits`).
    public var analysisUsesMatrixUnits: Bool { metal.analysisUsesMatrixUnits }
    /// The last picture's GPU stages (with `profilesStages`).
    public var lastStages: AV1MetalEncoder.StageTimes { metal.lastStages }
    /// An inter frame's motion search runs ahead of the filters it'd otherwise wait for
    /// (`AV1MetalEncoder.splitsMotion`; on). The same bytes either way.
    public var splitsMotion: Bool {
        get { metal.splitsMotion }
        set { metal.splitsMotion = newValue }
    }
    /// A picture's padded source is copied into a pooled set only where it changed since the
    /// picture the set holds (`AV1MetalEncoder.updatesSourcesInPlace`; on). The same bytes either way.
    public var updatesSourcesInPlace: Bool {
        get { metal.updatesSourcesInPlace }
        set { metal.updatesSourcesInPlace = newValue }
    }
    /// Sources copied whole and in place so far (`updatesSourcesInPlace`).
    public var sourcesCopied: (whole: Int, inPlace: Int) { (metal.sourcesCopiedWhole, metal.sourcesCopiedInPlace) }

    /// Compiles the kernels `init` leaves for a picture's first use (the analysis, at the general
    /// and at the fixed settings: `AV1MetalEncoder.analysisKernels`). On a cold Metal cache they
    /// take seconds: 10 s on an M5 Ultra (2026-11-17, a newly installed Host), which a live
    /// session's first picture can't wait for (the Host gives a silent encoder 3 s). Warm, it's
    /// milliseconds.
    ///
    /// Pass `includeGeneral: false` (the live Host's `HybridRegionEncoder`, which always runs
    /// `preset = .turbo` where `analysisIsFixed == true`) to skip compiling the 25 unused general
    /// analysis pipelines; they still compile lazily if a caller ever switches to a non-fixed preset.
    public func compileKernels(includeGeneral: Bool = true) throws {
        if includeGeneral {
            _ = try metal.analysisKernels(fixed: false)
        }
        _ = try metal.analysisKernels(fixed: true)
        if metal.motionSeed != nil { _ = try metal.motionSearch(seeded: true) }
    }

    /// The encoder's motion seed: in a mostly-new picture after a mostly-new picture (video), the
    /// window around the picture before's best ±4 and no motion's ±2, not ±8. On 60 fps video at
    /// 5K the motion search 5.4 → 4.8 ms, BD-rate −5.4 % (the seeds follow motion past ±8). Screens
    /// rarely have two mostly-new pictures in a row: app switching, tabs, windows and an IDE code
    /// as without it, a rotation of four screens 41 B smaller (BENCHMARKS "the motion search
    /// seeded with the picture before's").
    public static var defaultMotionSeed: AV1MetalEncoder.MotionSeed {
        var m = AV1MetalEncoder.MotionSeed()
        (m.zeroRadius, m.seedRadius, m.runsOnly) = (2, 4, true)
        return m
    }

    public init(device: any MTLDevice, kernels: AV1Kernels = .shipped) throws {
        // Compile the post-filter Metal library/pipelines alongside the main encoder's so a cold
        // cache overlaps both `makeLibrary(source:)` front-end compiles across CPU cores.
        final class PFBox: @unchecked Sendable {
            let device: any MTLDevice
            let kernels: AV1Kernels
            var result: Result<AV1MetalPostfilter, any Error>?
            let done = DispatchSemaphore(value: 0)
            init(device: any MTLDevice, kernels: AV1Kernels) { (self.device, self.kernels) = (device, kernels) }
        }
        let pfBox = PFBox(device: device, kernels: kernels)
        DispatchQueue.global(qos: .userInitiated).async {
            pfBox.result = Result { try AV1MetalPostfilter(device: pfBox.device, kernels: pfBox.kernels) }
            pfBox.done.signal()
        }
        let metalResult = Result { try AV1MetalEncoder(device: device, kernels: kernels) }
        pfBox.done.wait()
        metal = try metalResult.get()
        metal.preset = .turbo
        metal.decidesLeaves = true
        metal.reusesAnalysis = true
        metal.busyBlockPrune = 4
        metal.learnedPrune = Self.defaultLearnedPrune
        metal.leafTxSearchPixels = 0
        metal.leafChromaAngledModes = false
        metal.searchesSubpelMotion = true
        metal.interGate = 2
        metal.newPictureShapeMask = Self.defaultNewPictureShapeMask
        metal.motionSeed = Self.defaultMotionSeed
        postfilter = try pfBox.result!.get()
        guard let cpu = av1enc_hybrid_create(), let motion = av1enc_motion_create(), let readerMotion = av1enc_motion_create()
        else { throw Failure.encode("no CPU state") }
        self.cpu = cpu
        self.motion = motion
        self.readerMotion = readerMotion
        av1enc_hybrid_set_intrabc(cpu, 1)
        copyFinder = try CopyFinder()
        applyRDOQ()
        av1enc_hybrid_set_quick_tx_trials(cpu, quickTxTrials ? 1 : 0)
        av1enc_hybrid_set_tx_types(cpu, txTypes)
    }

    deinit {
        av1enc_hybrid_destroy(cpu)
        av1enc_motion_destroy(motion)
        av1enc_motion_destroy(readerMotion)
    }

    /// `motionSkip`'s state in a stream: what the searched frames found, newest last, and the
    /// frames skipped in a row. Pictures are decided in order on the stream's begin queue and
    /// recorded in order by their partitions' readers; picture i decides from the frames up to
    /// i - 2 (the last one whose read its analysis waits for), whenever the others are recorded.
    private struct MotionRule {
        var found: [(index: Int, share: Double)] = []
        var skipped = 0
        /// The last key frame decided (frames before it don't count).
        var key = 0

        /// Picture `index`'s copies, before its analysis begins: its search dropped when the rule
        /// says so.
        mutating func decide(_ index: Int, _ copies: inout Copies, rule: (threshold: Double, recheckEvery: Int)?, lookback: Int) {
            guard copies.motion != nil else {  // a key frame
                (found, skipped, key) = ([], 0, index)
                return
            }
            guard let rule, copies.candidates != nil else { return }
            let seen = found.filter { $0.index <= index - 2 }.suffix(8)
            let quiet = lookback > 0 && seen.count >= lookback && seen.suffix(lookback).allSatisfy { $0.share < rule.threshold }
            if quiet && skipped + 1 < rule.recheckEvery {
                copies.candidates = nil
                skipped += 1
            } else {
                skipped = 0
            }
        }

        /// What picture `index`, searched, found (`Timing.motionFound`; < 0: nothing coded).
        mutating func record(_ index: Int, _ share: Double) {
            guard index > key, share >= 0 else { return }
            found.append((index, share))
            if found.count > 16 { found.removeFirst() }
        }
    }
    /// `motionSkip`'s state (`MotionRule`), shared by the begin queue and the partitions' readers.
    private var motionRule = MotionRule()
    private let motionRuleLock = NSLock()

    /// A searched inter frame's `Timing.motionFound`: the area in blocks the analysis predicts by
    /// motion, of the coded 64×64s' (-1: not searched, or nothing coded).
    private static func motionFound(_ partition: AV1MetalEncoder.Partition, motion: [Int32]?) -> Double {
        guard let motion, !partition.inter.isEmpty, partition.inter.count == partition.blocks.count else { return -1 }
        var coded = 0
        for k in stride(from: 0, to: motion.count, by: 3) where motion[k] == 0 { coded += 1 }
        guard coded > 0 else { return -1 }
        var area = 0
        for (b, i) in zip(partition.blocks, partition.inter) where i.is_inter != 0 {
            let size = AV1MetalEncoder.blockSizes[Int(b.bsize)]
            area += size.w * size.h
        }
        return min(1, Double(area) / Double(coded * 64 * 64))
    }

    /// One picture.
    public func encode(_ picture: Picture, qindex: Int) throws -> Frame {
        var frame: Frame?
        try encode(count: 1, qindex: qindex, picture: { _ in picture }, output: { _, f in frame = f })
        guard let frame else { throw Failure.encode("no frame") }
        return frame
    }

    /// Pictures 0..<count, as one stream (`startStream`, `submit`, `endStream`): picture i + 1's
    /// analysis runs on the GPU while picture i is finished on the CPU. `output` gets them in
    /// order, on the caller's thread. With `interFrames`, they're one stream: the first a key frame
    /// and the rest inter frames. `written` gets each frame on the encoder's threads as soon as
    /// its bitstream exists.
    public func encode(count: Int, qindex: Int, effort: EffortProfile? = nil, picture: (Int) throws -> Picture,
                       written: (@Sendable (Int, Frame) -> Void)? = nil, output: (Int, Frame) throws -> Void) throws {
        guard count > 0 else { return }
        let box = Outbox()
        startStream { index, result in
            if case let .success(frame) = result { written?(index, frame) }
            box.put(result)
        }
        defer { endStream() }
        // (submitted six ahead: a picture's copies are decided on the copy queue as soon as it's
        // submitted, ahead of its analysis, which waits for the read of the picture two before it
        // anyway; three ahead left the copy finder, with long-term pictures, on the critical path)
        var submitted = 0
        func top(_ n: Int) throws {
            while submitted < min(count, n) {
                submit(try picture(submitted), qindex: qindex, effort: effort)
                submitted += 1
            }
        }
        try top(6)
        for i in 0..<count {
            let result = box.take()
            try top(i + 7)
            try output(i, try result.get())
        }
    }

    /// Frames from the stream's threads to `encode(count:)`'s caller, in order.
    private final class Outbox: @unchecked Sendable {
        private var results: [Result<Frame, any Error>] = []
        private let lock = NSLock()
        private let ready = DispatchSemaphore(value: 0)
        func put(_ r: Result<Frame, any Error>) {
            lock.withLock { results.append(r) }
            ready.signal()
        }
        func take() -> Result<Frame, any Error> {
            ready.wait()
            return lock.withLock { results.removeFirst() }
        }
    }

    // MARK: - A stream, picture by picture

    /// What `submit`'s `chooser` knows of a picture before its analysis begins.
    public struct PictureInfo: Sendable, Equatable {
        /// The picture's place in the stream (0: its first).
        public var index: Int
        /// A key frame: the stream's first picture, one submitted with `forceKey`, one of another
        /// size than the picture before, or every picture without `interFrames`.
        public var key: Bool
        /// The 64×64s it codes: all of a key frame's; an inter frame's that don't copy.
        public var coded: Int
        /// Its 64×64s.
        public var superblocks: Int
        /// It takes `newPictureEffort` (its qindex then gets the effort's `qindexDelta`).
        public var fast: Bool
        /// Spatial complexity for a key frame (`Picture.keyComplexity`), nil for inter frames.
        public var keyComplexity: Double?

        public init(index: Int, key: Bool, coded: Int, superblocks: Int, fast: Bool, keyComplexity: Double? = nil) {
            (self.index, self.key, self.coded, self.superblocks, self.fast, self.keyComplexity) =
                (index, key, coded, superblocks, fast, keyComplexity)
        }
    }

    /// A stream's state. The copy queue decides each picture's copies as soon as it's submitted
    /// (and the picture before's are decided); the begin queue its qindex, and starts its
    /// analysis, in order; the finish queue finishes each one (closed loop, filters) and starts its
    /// write, in order. Picture k's analysis begins once picture k - 2's partition is read (two at
    /// most are set up and not yet read: their buffers alternate), and its GPU work waits for
    /// picture k - 2's filters (`gate`): the batch loop's order, without a picture after it to wait for.
    private final class Stream: @unchecked Sendable {
        let output: @Sendable (Int, Result<Frame, any Error>) -> Void
        let copying = DispatchQueue(label: "glassact.av1.hybrid.copies", qos: .userInteractive)
        let begins = DispatchQueue(label: "glassact.av1.hybrid.begin", qos: .userInteractive)
        let finishes = DispatchQueue(label: "glassact.av1.hybrid.finish", qos: .userInteractive)
        /// `filtersDone` when the stream started: picture k's filters bring it to gateBase + k + 1.
        let gateBase: UInt64
        /// Pictures submitted (the caller's).
        var submitted = 0
        /// The copy queue's: the last picture whose copies were decided.
        var lastCopied: Picture?
        /// The begin queue's: the reads of the last two pictures begun (by index parity), and
        /// `newPictureEffort`'s run.
        var reads: [Later<Read>?] = [nil, nil]
        var newRun = 0
        /// The finish queue's: the last picture's write.
        var writing: Writing?
        /// The first picture that failed, and why: it and every one after it fail.
        private var brokenAt: (index: Int, error: any Error)?
        private let lock = NSLock()
        /// `failingPicture`, as the stream started.
        let failing: Int?

        init(gateBase: UInt64, failing: Int?, output: @escaping @Sendable (Int, Result<Frame, any Error>) -> Void) {
            self.gateBase = gateBase
            self.failing = failing
            self.output = output
        }

        func broken(at index: Int) -> (any Error)? {
            lock.withLock { brokenAt.flatMap { index >= $0.index ? $0.error : nil } }
        }
        var isBroken: Bool { lock.withLock { brokenAt != nil } }
        /// Marks the stream broken from `index` (the first failure wins).
        func breakAt(_ index: Int, _ error: any Error) {
            lock.withLock { if brokenAt == nil || index < brokenAt!.index { brokenAt = (index, error) } }
        }
    }
    private var stream: Stream?

    /// Starts a stream; none may be under way. `output` gets each submitted picture's frame, or why
    /// it has none, once each and in the order they were submitted, on one of the encoder's threads
    /// as soon as its bitstream exists. After a failure every later picture fails too: end the
    /// stream and start another, whose first picture is a key frame.
    public func startStream(output: @escaping @Sendable (Int, Result<Frame, any Error>) -> Void) {
        precondition(stream == nil, "a stream is under way")
        previous = nil
        previousInCPU = nil
        slotPlanes = Array(repeating: [], count: 8)
        slotPlanes16 = Array(repeating: [], count: 8)
        copyFinder.golden = interFrames && goldenFrames
        copyFinder.limit = longTermReferences
        copyFinder.reset()
        streamSB128 = interFrames && largeSuperblocks
        metal.largeSuperblocks = streamSB128
        motionRuleLock.withLock { motionRule = MotionRule() }
        stream = Stream(gateBase: filtersDone, failing: failingPicture, output: output)
    }

    /// The stream's next picture. Returns at once: its copies are decided and its analysis begins
    /// on the encoder's threads as soon as the analysis two pictures before it is read, and it is
    /// finished as soon as its own is and the picture before it is. So a picture with nothing after
    /// it comes out without waiting for one, and one submitted while the picture before is being
    /// finished is analyzed beside it.
    ///
    /// Its qindex: `chooser`'s, asked on the encoder's thread once its copies are known and before
    /// its analysis begins, else `qindex`. A key frame's then follows `keyFrameQindexDelta`, a fast
    /// picture's `newPictureEffort`'s offset. `forceKey`: a key frame (with `interFrames`; without,
    /// every picture is one).
    public func submit(_ picture: Picture, qindex: Int, forceKey: Bool = false,
                       chooser: (@Sendable (PictureInfo) -> Int)? = nil,
                       effort: EffortProfile? = nil) {
        guard let s = stream else { preconditionFailure("no stream") }
        let index = s.submitted
        s.submitted += 1
        let copies = Handoff<(copies: Copies, key: Bool)>()
        s.copying.async { self.copyStep(s, index, picture, forceKey: forceKey, into: copies) }
        s.begins.async { self.beginStep(s, index, picture, copies, qindex: qindex, chooser: chooser, effort: effort) }
    }

    /// A value from one queue to another.
    private final class Handoff<T>: @unchecked Sendable {
        private var value: T?
        private let ready = DispatchSemaphore(value: 0)
        func put(_ v: T) {
            value = v
            ready.signal()
        }
        func take() -> T {
            ready.wait()
            return value!
        }
    }

    /// Whether picture `index` is a key frame, and an inter frame's copies (the copy queue).
    private func copyStep(_ s: Stream, _ index: Int, _ p: Picture, forceKey: Bool,
                          into out: Handoff<(copies: Copies, key: Bool)>) {
        // (a change of size, chroma format, or bit depth is a key frame)
        let sameSize = s.lastCopied.map {
            $0.width == p.width && $0.height == p.height && $0.chroma444 == p.chroma444 && $0.bitDepth == p.bitDepth
        } ?? false
        let key = !interFrames || index == 0 || forceKey || !sameSize
        var copies = Copies()
        if interFrames {
            if key {
                if index > 0 { copyFinder.reset() }  // (every slot then holds the key frame)
            } else if let last = s.lastCopied {
                copyFinder.start(p, after: last, searchesMotion: searchesMotion)
                copies = copyFinder.wait()
            }
        }
        s.lastCopied = p
        out.put((copies, key))
    }

    /// Waits for every submitted picture to come out, and ends the stream. Every picture's analysis
    /// is done and its source back in the pool.
    public func endStream() {
        guard let s = stream else { return }
        s.copying.sync {}
        s.begins.sync {}
        s.finishes.sync {
            _ = try? s.writing?.end()
            s.writing = nil
        }
        copyFinder.drain()
        // (no analysis waits for filters that won't come)
        filtersDone = max(filtersDone, s.gateBase + UInt64(s.submitted) + 1)
        metal.openGate(filtersDone)
        stream = nil
    }

    /// A fast picture's qindex, for frames at `qindex` (`newPictureEffort`'s offset, or `delta`).
    private func fastQindex(_ qindex: Int, delta: Int? = nil) -> Int {
        guard let d = delta ?? newPictureEffort?.qindexDelta, d != 0, qindex > 0 else { return qindex }
        return min(255, max(1, qindex + d))
    }

    /// Picture `index`'s copies, qindex and analysis (the begin queue).
    private func beginStep(_ s: Stream, _ index: Int, _ p: Picture, _ decided: Handoff<(copies: Copies, key: Bool)>,
                           qindex: Int, chooser: (@Sendable (PictureInfo) -> Int)?, effort profile: EffortProfile? = nil) {
        if index >= 2 { _ = try? s.reads[index % 2]?.wait() }
        var (copies, key) = decided.take()
        Self.trace("begin step \(index)")
        if s.isBroken {
            s.finishes.async { self.failStep(s, index, nil) }
            return
        }
        do {
            if interFrames && key { metal.forgetAnalysis() }  // (the cache may hold inter frames' analysis)
            if interFrames {
                motionRuleLock.withLock { motionRule.decide(index, &copies, rule: motionSkip, lookback: motionSkipLookback) }
            }
            let interEffort = key ? nil : takesEffort(&copies, run: &s.newRun, profile: profile)
            if key { s.newRun = 0 }
            let fast = interEffort != nil
            let sbs = ((p.width + 63) / 64) * ((p.height + 63) / 64)
            let coded = copies.skip.map { $0.count(where: { $0 == 0 }) } ?? sbs
            let complexity = (key && chooser != nil) ? p.keyComplexity : nil
            let base = chooser?(PictureInfo(index: index, key: key, coded: coded, superblocks: sbs, fast: fast,
                                            keyComplexity: complexity)) ?? qindex
            let keyEffort = key ? profile?.key : nil
            let q = key ? keyFrameQindex(base, delta: keyEffort?.qindexDelta)
                : fast ? fastQindex(base, delta: interEffort?.qindexDelta) : base
            let gate: UInt64 = index >= 2 ? s.gateBase + UInt64(index - 1) : 0
            var pending = try begin(p, copies, qindex: q, after: gate, fast: fast, run: s.newRun,
                                    interEffort: interEffort, keyEffort: keyEffort, profile: profile)
            read(&pending, of: p, index: index, after: s.reads[(index + 1) % 2])
            s.reads[index % 2] = pending.read
            let started = pending
            s.finishes.async { self.finishStep(s, index, p, started) }
        } catch {
            s.breakAt(index, error)
            s.finishes.async { self.failStep(s, index, error) }
        }
    }

    /// Picture `index`'s closed loop and filters, and its write begun (the finish queue).
    private func finishStep(_ s: Stream, _ index: Int, _ p: Picture, _ pending: Pending) {
        if s.broken(at: index) != nil {
            // (its analysis runs on: wait for it, so that nothing after it waits on what it holds)
            if let got = try? pending.read?.wait() { metal.keepSource(got.partition.pooledSource) }
            failStep(s, index, nil)
            return
        }
        do {
            try autoreleasepool {
                let got = try pending.read?.wait() ?? Read(partition: pending.partition.wait())
                let partition = got.partition
                // the picture before's source back to the pool: its closed loop and filters, and
                // this picture's analysis (whose motion search read it), are done
                if pending.read != nil { metal.keepSource(partition.pooledSource) }
                if index == s.failing { throw Failure.encode("picture \(index) fails (failingPicture)") }
                Self.trace("partition \(index)")
                let t0 = CACurrentMediaTime()
                var timing = Timing()
                timing.analysis = partition.gpuSeconds
                let sbs = ((2 * ((p.width + 7) >> 3) + 15) >> 4) * ((2 * ((p.height + 7) >> 3) + 15) >> 4)
                timing.kept = Double(pending.partition.keptSuperblocks) / Double(max(1, sbs))
                timing.motion = pending.motionSeconds
                timing.motionFound = got.found
                timing.fast = pending.fast
                timing.qindex = pending.qindex
                timing.shiftCandidates = pending.shiftCandidates
                // the picture before's write runs beside this closed loop; finish takes it back
                // before this picture's write begins
                let output = s.output
                let (w, _) = try finish(p, partition: partition, applied: got.applied, motion: pending.motion,
                                        searchesMotion: pending.searchesMotion,
                                        refs: pending.refs, qindex: pending.qindex, fast: pending.fast,
                                        closedLoopEffort: pending.closedLoop,
                                        qmap: pending.qmap, hashes: pending.hashes, timing: timing, started: t0,
                                        writingBefore: s.writing, written: { output(index, $0) })
                s.writing = w
            }
        } catch {
            s.breakAt(index, error)
            failStep(s, index, error)
        }
    }

    /// Picture `index` fails (the finish queue): after the picture before it came out, and with the
    /// gate open past every analysis that may be under way, which won't have its filters.
    private func failStep(_ s: Stream, _ index: Int, _ error: (any Error)?) {
        _ = try? s.writing?.end()  // (the picture before is out: its frame, or its failure)
        s.writing = nil
        // pictures up to index + 3 may have begun; their analyses wait for gates up to
        // gateBase + index + 2
        filtersDone = max(filtersDone, s.gateBase + UInt64(index) + 3)
        metal.openGate(filtersDone)
        s.output(index, .failure(error ?? s.broken(at: index) ?? Failure.encode("stream broken")))
    }

    /// A measurement (BENCHMARKS "a picture in two steps"), not a mode anything ships: one stream
    /// that codes each picture twice, first at `coarseQindex` as `encode(count:)` would, then at
    /// `qindex` as an inter frame that copies in place what the first copied and codes the rest,
    /// its motion search from no shift against the first step's decoded picture (the analysis's reference too, so
    /// one picture is finished before the next begins: nothing overlaps). `output` gets the
    /// picture's index, the step (0 or 1) and the frame. Needs `interFrames`.
    public func encodeTwoSteps(count: Int, coarseQindex: Int, qindex: Int, picture: (Int) throws -> Picture,
                               output: (Int, Int, Frame) throws -> Void) throws {
        guard count > 0, interFrames else { return }
        previous = nil
        previousInCPU = nil
        slotPlanes = Array(repeating: [], count: 8)
        slotPlanes16 = Array(repeating: [], count: 8)
        copyFinder.golden = goldenFrames
        copyFinder.limit = longTermReferences
        copyFinder.reset()
        streamSB128 = largeSuperblocks
        metal.largeSuperblocks = streamSB128
        func code(_ p: Picture, _ copies: Copies, _ q: Int) throws -> Frame {
            // (the second step's motion search predicts from a decoded luma plane set as a 4:2:0
            // source, `AV1MetalEncoder.setReference`, which a 4:4:4 or 10-bit picture's source doesn't match)
            guard !p.chroma444, !p.is10Bit else { throw Failure.encode("encodeTwoSteps takes 8-bit 4:2:0 pictures") }
            metal.forgetAnalysis()  // (the same source at another q, or against another reference)
            let pending = try begin(p, copies, qindex: q)
            let partition = try pending.partition.wait()
            var timing = Timing()
            timing.analysis = metal.lastGPUSeconds
            timing.motion = pending.motionSeconds
            timing.motionFound = Self.motionFound(partition, motion: pending.motion)
            let (writing, _) = try finish(p, partition: partition, motion: pending.motion, searchesMotion: pending.searchesMotion,
                                          refs: pending.refs, qindex: q,
                                          qmap: pending.qmap, hashes: pending.hashes, timing: timing, started: CACurrentMediaTime(),
                                          writingBefore: nil, written: nil)
            return try writing.end()
        }
        var last: Picture?
        for i in 0..<count {
            let p = try picture(i)
            var copies = Copies()
            if let last {
                copyFinder.start(p, after: last, searchesMotion: searchesMotion)
                copies = copyFinder.wait()
            }
            try output(i, 0, try code(p, copies, i == 0 ? keyFrameQindex(coarseQindex) : coarseQindex))
            let decoded = previousDecoded(width: p.width, height: p.height)
            guard decoded.count == 3 else { throw Failure.encode("two steps: no decoded picture") }
            try decoded[0].withUnsafeBufferPointer { try metal.setReference(y: $0.baseAddress!, width: p.width, height: p.height) }
            // (the second step's vectors are its motion search's, at its precision: `again` searches)
            try output(i, 1, try code(p, copyFinder.again(p, after: copies), qindex))
            last = p
        }
    }

    /// GA_TIMELINE (diagnostics): each picture's stages as they start and end, and the GPU's
    /// command buffers, on stderr as `tl <ms> <what>` (BENCHMARKS "where a new picture's period goes").
    static let traces = ProcessInfo.processInfo.environment["GA_TIMELINE"] != nil
    static func trace(_ what: @autoclosure () -> String) {
        guard traces else { return }
        FileHandle.standardError.write("tl \(String(format: "%.3f", CACurrentMediaTime() * 1000)) \(what())\n".data(using: .utf8)!)
    }

    /// Work on a thread of its own, and its result.
    private final class Later<T>: @unchecked Sendable {
        private var result: Result<T, any Error>?
        private let done = DispatchSemaphore(value: 0)

        init(qos: DispatchQoS.QoSClass = .userInitiated, _ work: @escaping @Sendable () throws -> T) {
            DispatchQueue.global(qos: qos).async {
                self.result = Result { try work() }
                self.done.signal()
            }
        }

        func wait() throws -> T {
            done.wait()
            done.signal()  // for a later wait (an encode that threw)
            return try result!.get()
        }
    }

    /// A picture's bitstream, written on a thread of its own while the next picture's closed loop
    /// runs (av1enc_hybrid_write_begin, av1enc_write_job_run): begun once its filters are chosen,
    /// taken back (`end`) on the encoder's thread before the next picture's write begins, which
    /// needs the writer's state again. `written` gets the frame on the writer's thread as soon as
    /// its bitstream exists.
    private final class Writing: @unchecked Sendable {
        private let cpu: OpaquePointer?
        private var job: OpaquePointer?
        private let frameParams: av1g_frame_params
        private let planes: [[UInt8]]
        private let planes16: [[UInt16]]
        private var timing: Timing
        private let t0: Double, t2: Double
        private var result: Result<Frame, any Error>?
        private let done = DispatchSemaphore(value: 0)

        /// Starts writing the last closed loop's picture with the filters' choices.
        init(cpu: OpaquePointer, search: AV1MetalPostfilter.Search, sbCols: Int, flags: UInt32, timing: Timing,
             t0: Double, t2: Double, written: (@Sendable (Result<Frame, any Error>) -> Void)?) throws {
            self.cpu = cpu
            frameParams = search.params
            planes = search.planes
            planes16 = search.planes16
            self.timing = timing
            self.t0 = t0
            self.t2 = t2
            var params = search.params
            var message = [CChar](repeating: 0, count: 256)
            var job: OpaquePointer?
            let rc = search.superblockCDEF.withUnsafeBufferPointer { cdef in
                av1enc_hybrid_write_begin(cpu, &params, cdef.baseAddress, Int32(sbCols), flags, &job, &message, 256)
            }
            guard rc == AV1G_OK, let job else { throw Failure.encode("writer (\(rc)): \(Self.text(message))") }
            self.job = job
            DispatchQueue.global(qos: .userInitiated).async {
                self.result = Result { try self.write() }
                if let written, let result = self.result { written(result) }
                self.done.signal()
            }
        }

        /// A picture already written.
        init(_ frame: Frame) {
            (cpu, job, frameParams, planes, planes16, timing, t0, t2) = (nil, nil, frame.params, frame.planes, frame.planes16, frame.timing, 0, 0)
            result = .success(frame)
            done.signal()
        }

        /// The picture's frame, once written; the job taken back. On the encoder's thread; again
        /// after the first, the same result.
        func end() throws -> Frame {
            done.wait()
            done.signal()  // for a later end (an encode that threw)
            if let job, let cpu {
                self.job = nil
                var message = [CChar](repeating: 0, count: 256)
                let rc = av1enc_hybrid_write_end(cpu, job, &message, 256)
                if rc != AV1G_OK, case .success = result {
                    result = .failure(Failure.encode("writer (\(rc)): \(Self.text(message))"))
                }
            }
            return try result!.get()
        }

        private func write() throws -> Frame {
            guard let job else { throw Failure.encode("writer: no job") }
            var message = [CChar](repeating: 0, count: 256)
            AV1HybridEncoder.trace("writer start")
            let wrc = av1enc_write_job_run(job, &message, 256)
            guard wrc == AV1G_OK else { throw Failure.encode("writer (\(wrc)): \(Self.text(message))") }
            var bytes: UnsafePointer<UInt8>?
            var size = 0
            av1enc_write_job_bitstream(job, &bytes, &size)
            guard let bytes else { throw Failure.encode("writer: no bitstream") }
            let obu = Array(UnsafeBufferPointer(start: bytes, count: size))
            let t3 = CACurrentMediaTime()
            AV1HybridEncoder.trace("writer end")
            timing.writer = t3 - t2
            timing.wall = t3 - t0
            return Frame(obu: obu, planes: planes, planes16: planes16, params: frameParams, timing: timing)
        }

        static func text(_ message: [CChar]) -> String {
            String(decoding: message.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        }
    }

    /// A picture's analysis under way, and its copies (an inter frame's).
    /// A picture's intra block copy hashes, taken while its analysis runs (`begin`), for its
    /// closed loop (av1enc_ibc_hashes): from `hashPool`, and back to it once given.
    private final class IbcHashes: @unchecked Sendable {
        let handle: OpaquePointer
        init() throws {
            guard let h = av1enc_ibc_hashes_create() else { throw Failure.encode("no hashes") }
            handle = h
        }
        deinit { av1enc_ibc_hashes_destroy(handle) }
    }
    private var hashPool: [IbcHashes] = []
    private let hashPoolLock = NSLock()
    private func takeHashes() throws -> IbcHashes {
        hashPoolLock.lock()
        defer { hashPoolLock.unlock() }
        return try hashPool.popLast() ?? IbcHashes()
    }
    private func give(_ hashes: IbcHashes) {
        hashPoolLock.lock()
        defer { hashPoolLock.unlock() }
        hashPool.append(hashes)
    }

    private struct Pending {
        var partition: AV1MetalEncoder.PendingPartition
        /// The partition, read on a thread of its own (`read(_:after:)`), or nil: read on the caller's.
        var read: Later<Read>? = nil
        /// Per 64×64: copy, dx, dy (nil: a key frame or a still picture).
        var motion: [Int32]?
        /// An inter frame's coded 64×64s are searched for motion (its copies had candidates): the
        /// header's mv_precision follows.
        var searchesMotion = false
        var motionSeconds = 0.0
        /// The picture's qindex per 64×64 (`sbQindex`'s), or nil.
        var qmap: [UInt8]? = nil
        /// A key frame's intra block copy hashes, or nil.
        var hashes: IbcHashes? = nil
        /// An inter frame's reference slots (nil: a key frame or a still picture).
        var refs: Refs? = nil
        /// The picture's qindex, whether it takes `newPictureEffort`, and its closed-loop levers.
        var qindex = 0
        var fast = false
        var closedLoop: ClosedLoopEffort? = nil
        /// The shifts its copies proposed to the motion search (-1: none searched).
        var shiftCandidates = -1
    }

    /// An inter frame's reference slots: LAST_FRAME's, GOLDEN_FRAME's + 1 (0: none), the slots it
    /// refreshes, and whether it swaps (it was mostly new: the previous picture, in LAST_FRAME's
    /// slot, is kept there as a long-term picture, and this one goes into `refresh`'s slot, which
    /// becomes LAST_FRAME's: the long-term picture it held is replaced or evicted).
    struct Refs {
        var last = 0, golden = 0, refresh = 1
        var swaps = false
        /// A stream's first inter frame, with more than one long-term picture: the key frame (its
        /// reference) is the first, in this slot (-1: none).
        var keepsKey = -1
        /// GOLDEN_FRAME's long-term picture's rank by use (`Timing.goldenRank`).
        var goldenRank = -1
    }

    /// Decides inter frames' copies on a thread of its own, with a motion handle of its own (the
    /// encoder's applies them, which doesn't read what classifying left in it).
    private final class CopyFinder: @unchecked Sendable {
        private let motion: OpaquePointer
        private var result: Copies?
        private var running = false
        private let done = DispatchSemaphore(value: 0)
        /// `goldenFrames`, and `longTermReferences`: the long-term pictures and the slots, as of the
        /// next picture (the pictures are classified in order)
        var golden = false
        var limit = 1
        private struct LongTerm {
            var slot: Int
            var source: Picture
        }
        /// Most recently used (copied from, or kept) first.
        private var longTerm: [LongTerm] = []
        private var lastSlot = 0
        /// The slot of a long-term picture that holds the current scene's older state, which the
        /// scene's end replaces when it's left: the key frame's, in the first scene. (A scene
        /// entered from a long-term picture replaces it with its first picture, as LAST_FRAME's.)
        private var sceneSlot: Int?
        /// The next picture classified is the stream's first inter frame, and its reference, the
        /// key frame, becomes the first long-term picture (with `limit` > 1).
        private var keyPending = false

        /// The last picture classified, whose row and column hashes the motion handle kept: the
        /// next one's, when it's the picture before (`av1enc_motion_set_continues`). Held, so its
        /// storage isn't another picture's while it's compared.
        private var lastClassified: Picture?

        /// A stream starts (after its key frame every slot holds it; no GOLDEN_FRAME yet).
        func reset() {
            lastClassified = nil
            longTerm = []
            lastSlot = 0
            sceneSlot = nil
            keyPending = golden && limit > 1
        }

        init() throws {
            guard let motion = av1enc_motion_create() else { throw Failure.encode("no CPU state") }
            self.motion = motion
        }

        deinit { av1enc_motion_destroy(motion) }

        /// Starts deciding picture `p`'s 64×64s that copy `prev` (none unless they're the same size).
        func start(_ p: Picture, after prev: Picture, searchesMotion: Bool) {
            running = true
            DispatchQueue.global(qos: .userInitiated).async {
                self.result = self.copies(of: p, after: prev, searchesMotion: searchesMotion)
                self.done.signal()
            }
        }

        /// The started picture's copies.
        func wait() -> Copies {
            guard running else { return Copies() }
            done.wait()
            running = false
            defer { result = nil }
            return result ?? Copies()
        }

        /// Waits for any started picture (an encode that threw).
        func drain() { _ = wait() }

        /// A frame that codes the last picture again (`encodeTwoSteps`): what `first` copied is
        /// copied from it in place (it was already as good as what it copied) and the rest is
        /// coded, with no shift as the motion search's one candidate. LAST_FRAME's slot is refreshed.
        func again(_ p: Picture, after first: Copies) -> Copies {
            let nsb = ((p.width + 63) / 64) * ((p.height + 63) / 64)
            let g = longTerm.first.flatMap { $0.source.width == p.width && $0.source.height == p.height ? $0 : nil }
            let copied = (0..<nsb).map { i in UInt8(first.skip.map { $0[i] != 0 ? 1 : 0 } ?? 0) }
            var m = [Int32](repeating: 0, count: 3 * nsb)
            for i in 0..<nsb { m[3 * i] = Int32(copied[i]) }
            return Copies(motion: m, skip: copied, candidates: [0, 0],
                          refs: Refs(last: lastSlot, golden: g.map { $0.slot + 1 } ?? 0, refresh: 1 << lastSlot))
        }

        /// Whether `a` and `b` are one picture: the same planes' storage (so the same samples).
        private static func sameStorage(_ a: Picture, _ b: Picture) -> Bool {
            guard a.width == b.width && a.height == b.height && a.chroma444 == b.chroma444 && a.bitDepth == b.bitDepth else { return false }
            if let pa = a.pooled, let pb = b.pooled { return pa === pb }
            guard a.pooled == nil && b.pooled == nil else { return false }
            if a.is10Bit {
                func same16(_ x: [UInt16], _ y: [UInt16]) -> Bool {
                    x.count == y.count && x.withUnsafeBufferPointer { px in y.withUnsafeBufferPointer { px.baseAddress == $0.baseAddress } }
                }
                return same16(a.y16, b.y16) && same16(a.u16, b.u16) && same16(a.v16, b.v16)
            }
            func same(_ x: [UInt8], _ y: [UInt8]) -> Bool {
                x.count == y.count && x.withUnsafeBufferPointer { px in y.withUnsafeBufferPointer { px.baseAddress == $0.baseAddress } }
            }
            return same(a.y, b.y) && same(a.u, b.u) && same(a.v, b.v)
        }

        private func copies(of p: Picture, after prev: Picture, searchesMotion: Bool) -> Copies {
            guard prev.width == p.width, prev.height == p.height, prev.chroma444 == p.chroma444, prev.bitDepth == p.bitDepth else {
                reset()  // (a key frame, which every slot then holds)
                return Copies()
            }
            // (4:4:4: full-size chroma, copied at the luma shift, odd ones too; the long-term
            // pictures are the stream's, so its format)
            av1enc_motion_set_chroma_444(motion, p.chroma444 ? 1 : 0)
            let tm = CACurrentMediaTime()
            // (the hashes kept from the last picture classified are prev's when it's prev itself)
            av1enc_motion_set_continues(motion, lastClassified.map { Self.sameStorage($0, prev) } == true ? 1 : 0)
            lastClassified = p
            var keepsKey = -1
            if keyPending {
                keyPending = false
                (longTerm, sceneSlot, keepsKey) = ([LongTerm(slot: 1, source: prev)], 1, 1)
            }
            let goldenIDs = longTerm.map(\.source.id)
            goldenIDs.withUnsafeBufferPointer { ids in
                av1enc_motion_set_ids(motion, p.id, prev.id, ids.baseAddress, Int32(ids.count))
            }
            let nsb = ((p.width + 63) / 64) * ((p.height + 63) / 64)
            // (the caller's map of what changed since prev, the picture submitted before it)
            if let changed = p.changed, changed.count == nsb {
                changed.withUnsafeBufferPointer { av1enc_motion_set_changed(motion, $0.baseAddress, Int32($0.count)) }
                AV1HybridEncoder.trace("copies: change map, \(changed.count(where: { $0 != 0 })) of \(nsb) marked")
            }
            var m = [Int32](repeating: 0, count: 3 * nsb)
            let cw = Int32(p.chromaSize.width)
            let strides: [Int32] = [Int32(p.width), cw, cw]
            var chosen: Int32 = -1
            let oldStrides = [[Int32]](repeating: strides, count: longTerm.count).flatMap { $0 }
            if p.is10Bit {
                AV1HybridEncoder.planes16(p) { cur in
                    AV1HybridEncoder.planes16(prev) { before in
                        AV1HybridEncoder.planes16(longTerm.map(\.source)[...]) { olds in
                            _ = av1enc_motion_classify_multi_16(motion, cur, strides, before, strides, olds, oldStrides,
                                                                Int32(longTerm.count), Int32(p.width), Int32(p.height), 3, 8,
                                                                &m, &chosen)
                        }
                    }
                }
            } else {
                AV1HybridEncoder.planes(p) { cur in
                    AV1HybridEncoder.planes(prev) { before in
                        AV1HybridEncoder.planes(longTerm.map(\.source)[...]) { olds in
                            _ = av1enc_motion_classify_multi(motion, cur, strides, before, strides, olds, oldStrides,
                                                             Int32(longTerm.count), Int32(p.width), Int32(p.height), 3, 8,
                                                             &m, &chosen)
                        }
                    }
                }
            }
            // the reference slots, and the long-term pictures for the next picture
            let fromLast = (0..<nsb).filter { m[3 * $0] == 1 }.count
            let fromGolden = (0..<nsb).filter { m[3 * $0] == 2 }.count
            let k = Int(chosen)
            var refs = Refs(last: lastSlot, golden: k >= 0 ? longTerm[k].slot + 1 : 0, refresh: 1 << lastSlot,
                            keepsKey: keepsKey, goldenRank: k)
            if k > 0, fromGolden > 0 { longTerm.insert(longTerm.remove(at: k), at: 0) }
            if golden && 2 * fromLast < nsb {
                // the previous picture, the end of the scene this one leaves, is kept where it is.
                // This one goes into the slot of the long-term picture it returns to (an earlier
                // state of its scene: GOLDEN_FRAME's, if that gave it at least half of what
                // LAST_FRAME didn't), which it supersedes; else the slot of the older state of the
                // scene it leaves, a free one, or the least recently used one's.
                let entered = k >= 0 && 2 * fromGolden >= nsb - fromLast ? refs.golden - 1 : -1
                let target: Int
                if let i = longTerm.firstIndex(where: { $0.slot == entered }) {
                    target = longTerm.remove(at: i).slot
                } else if let s = sceneSlot, let i = longTerm.firstIndex(where: { $0.slot == s }) {
                    target = longTerm.remove(at: i).slot
                } else if longTerm.count < limit {
                    target = (0..<8).first { t in t != lastSlot && !longTerm.contains { $0.slot == t } } ?? 0
                } else {
                    target = longTerm.removeLast().slot
                }
                sceneSlot = nil
                longTerm.insert(LongTerm(slot: lastSlot, source: prev), at: 0)
                (refs.refresh, refs.swaps) = (1 << target, true)
                lastSlot = target
            }
            var candidates: [Int32]?
            if searchesMotion {
                var c = [Int32](repeating: 0, count: 2 * Int(GP_ME_CANDS))
                c.removeLast(c.count - 2 * Int(av1enc_motion_candidates(motion, &c, GP_ME_CANDS)))
                candidates = c
            }
            return Copies(motion: m, skip: (0..<nsb).map { UInt8(m[3 * $0]) }, candidates: candidates,
                          seconds: CACurrentMediaTime() - tm, refs: refs, from: prev.id)
        }
    }

    /// An inter frame's copies, decided before its analysis (none: a key frame).
    private struct Copies {
        /// Per 64×64: copy, dx, dy.
        var motion: [Int32]?
        /// Per 64×64: nonzero where it's a copy (not analyzed).
        var skip: [UInt8]?
        /// The frame's shift candidates for the motion search (nil: no motion search).
        var candidates: [Int32]?
        var seconds = 0.0
        /// The frame's reference slots.
        var refs: Refs?
        /// The picture its copies compare against (`Picture.id`; 0: none).
        var from: UInt64 = 0
    }

    /// A partition as its reader leaves it: with an inter frame's motion applied (the blocks in
    /// decode order with the copies' and the searched blocks' motion), or nil: `finish` applies it.
    private struct Read {
        var partition: AV1MetalEncoder.Partition
        var applied: Applied? = nil
        /// `Timing.motionFound`.
        var found = -1.0
    }

    /// An inter frame's blocks with its motion applied (`av1enc_motion_apply_ex`), and the area of
    /// its coded inter blocks in samples.
    private struct Applied {
        var blocks: [av1g_block], inter: [av1g_block_inter], lumaTx: [UInt8]
        var searchedArea = 0
    }

    /// Picture `p`'s motion (`sbMotion`: per 64×64 copy, dx, dy) applied to its partition with
    /// `handle`'s scratch.
    private func apply(_ handle: OpaquePointer, _ sbMotion: [Int32], to partition: AV1MetalEncoder.Partition,
                       width: Int, height: Int) throws -> Applied {
        var outBlocks: UnsafePointer<av1g_block>?, outInter: UnsafePointer<av1g_block_inter>?, outTx: UnsafePointer<UInt8>?
        let n = partition.blocks.withUnsafeBufferPointer { b in
            partition.lumaTxTypes.withUnsafeBufferPointer { t in
                partition.inter.withUnsafeBufferPointer { searched in
                    av1enc_motion_apply_ex(handle, sbMotion, b.baseAddress, UInt32(b.count), gpuDecides ? t.baseAddress : nil,
                                           searched.count == b.count ? searched.baseAddress : nil,
                                           Int32(width), Int32(height), streamSB128 ? 1 : 0,
                                           Int32(tiling.columnsLog2), Int32(tiling.rowsLog2), &outBlocks, &outInter, &outTx)
                }
            }
        }
        guard n > 0, let outBlocks, let outInter, let outTx else { throw Failure.encode("motion: no blocks") }
        var applied = Applied(blocks: Array(UnsafeBufferPointer(start: outBlocks, count: Int(n))),
                              inter: Array(UnsafeBufferPointer(start: outInter, count: Int(n))),
                              lumaTx: Array(UnsafeBufferPointer(start: outTx, count: Int(n))))
        for (b, i) in zip(applied.blocks, applied.inter) where i.is_inter != 0 && b.skip == 0 {
            let size = AV1MetalEncoder.blockSizes[Int(b.bsize)]
            applied.searchedArea += size.w * size.h
        }
        return applied
    }

    /// Reads `p`'s partition (of `picture`) on a thread of its own as soon as its analysis ends,
    /// after the picture before's (`previous`: their kept analysis is read in order, and they
    /// share `readerMotion`), and applies an inter frame's motion to it. Its source isn't handed
    /// back: the caller does that (`AV1MetalEncoder.keepSource`) when the picture before's closed
    /// loop and filters are done with theirs.
    private func read(_ p: inout Pending, of picture: Picture, index: Int, after previous: Later<Read>?) {
        let partition = p.partition, motion = interFrames ? p.motion : nil, sbMotion = p.motion
        let (width, height) = (picture.width, picture.height)
        // (above the closed loop's threads, which take every core: it's short, and the next
        // analysis and closed loop wait for it)
        p.read = Later(qos: .userInteractive) {
            _ = try previous?.wait()
            AV1HybridEncoder.trace("read wait")
            var read = Read(partition: try partition.wait(keepsSource: false))
            AV1HybridEncoder.trace("read")
            // what it found, for `motionSkip`'s decisions of the pictures from index + 2 on
            read.found = Self.motionFound(read.partition, motion: sbMotion)
            self.motionRuleLock.withLock { self.motionRule.record(index, read.found) }
            if let motion {
                read.applied = try self.apply(self.readerMotion, motion, to: read.partition, width: width, height: height)
                AV1HybridEncoder.trace("applied")
            }
            return read
        }
    }

    /// Starts picture `p`'s analysis, without its copies; its GPU work waits for `gate` to reach
    /// `after` (`AV1MetalEncoder.beginPartition(after:)`).
    private func begin(_ p: Picture, _ copies: Copies, qindex: Int, after gateValue: UInt64 = 0, fast: Bool = false,
                       run: Int = 0, interEffort: NewPictureEffort? = nil,
                       keyEffort: EffortProfile.KeyEffort? = nil, profile: EffortProfile? = nil) throws -> Pending {
        Self.trace("begin")
        // (a 4:4:4 picture's analysis decides on a 4:2:0 copy of its chroma, which the GPU makes)
        if p.is10Bit {
            guard !p.chroma444 else { throw Failure.encode("10-bit 4:4:4 is not supported") }
            let (cw, ch) = p.chromaSize
            guard p.yCount == p.width * p.height, p.uCount == cw * ch, p.vCount == cw * ch else {
                throw Failure.encode("10-bit picture \(p.width)×\(p.height): planes of \(p.yCount), \(p.uCount), \(p.vCount) samples")
            }
        } else if p.chroma444 {
            guard p.yCount == p.width * p.height, p.uCount == p.yCount, p.vCount == p.yCount else {
                throw Failure.encode("4:4:4 picture \(p.width)×\(p.height): planes of \(p.yCount), \(p.uCount), \(p.vCount) samples")
            }
        }
        let activeInter = fast ? (interEffort ?? newPictureEffort) : nil
        var effort: AV1MetalEncoder.NewPictureAnalysis?
        let applyAlways: Bool
        let closedLoop: ClosedLoopEffort?
        if let keyEffort {
            effort = keyEffort.analysis
            applyAlways = true
            closedLoop = ClosedLoopEffort(searchesTxTypes: keyEffort.searchesTxTypes, usesRDOQ: keyEffort.usesRDOQ,
                                          rdoqMinCoefficients: nil, cdef: keyEffort.cdef, subpel: nil)
        } else if let activeInter {
            var a = activeInter.analysis
            if run > activeInter.runShapesAfter {
                if let m = activeInter.runShapeMask { a.shapeMask = m }
                if let x = activeInter.runModeEps { a.modeEps = x }
            }
            effort = a
            applyAlways = profile != nil
            closedLoop = ClosedLoopEffort(searchesTxTypes: activeInter.searchesTxTypes, usesRDOQ: activeInter.usesRDOQ,
                                          rdoqMinCoefficients: activeInter.rdoqMinCoefficients,
                                          cdef: activeInter.cdef, subpel: activeInter.analysis.subpel)
        } else {
            effort = nil
            applyAlways = false
            closedLoop = nil
        }
        let sbs = ((p.width + 63) / 64) * ((p.height + 63) / 64)
        let qmap = sbQindex?(p, qindex).flatMap { $0.count == sbs ? $0 : nil }
        // what changed since the picture its copies compare against: all but its 64×64s copied
        // from it unchanged (LAST_FRAME's, at no shift)
        let changes = copies.motion.flatMap { m -> [UInt8]? in
            copies.from == 0 ? nil : (0..<m.count / 3).map { i in m[3 * i] == 1 && m[3 * i + 1] == 0 && m[3 * i + 2] == 0 ? 0 : 1 }
        }
        let source = AV1MetalEncoder.SourceChange(id: p.id, from: changes == nil ? 0 : copies.from, changed: changes)
        let extSource: [any MTLBuffer]? = p.pooled.map { [$0.yBuf, $0.uBuf, $0.vBuf] }
        let partition: AV1MetalEncoder.PendingPartition
        if p.is10Bit {
            partition = try p.withY16 { y in
                try p.withU16 { u in
                    try p.withV16 { v in
                        try metal.beginPartition16(y: y.baseAddress!, u: u.baseAddress!, v: v.baseAddress!,
                                                   width: p.width, height: p.height, qindex: qindex, skip: copies.skip,
                                                   motion: copies.candidates, sbQindex: qmap, after: gateValue, newPicture: effort,
                                                   source: source, sourceBuffers: extSource, sourceOwner: p.pooled,
                                                   applyNewPictureAlways: applyAlways,
                                                   learnedPruneMinSuperblocks: profile?.learnedPruneMinSuperblocks,
                                                   learnedPruneOverShare: profile?.interOverShare,
                                                   learnedPruneMinCoded: profile?.interMinCoded,
                                                   angleDeltasUpToShare: profile?.angleDeltasUpToShare,
                                                   interGateOverShare: profile?.interOverShare)
                    }
                }
            }
        } else {
            partition = try p.withY { y in
                try p.withU { u in
                    try p.withV { v in
                        try metal.beginPartition(y: y.baseAddress!, u: u.baseAddress!, v: v.baseAddress!,
                                                 width: p.width, height: p.height, qindex: qindex, skip: copies.skip,
                                                 motion: copies.candidates, sbQindex: qmap, after: gateValue, newPicture: effort,
                                                 removesShapes: p.chroma444 && chroma444Palettes && !fast ? Self.chroma444RemovedShapes : 0,
                                                 chroma444: p.chroma444, source: source,
                                                 sourceBuffers: extSource, sourceOwner: p.pooled,
                                                 applyNewPictureAlways: applyAlways,
                                                 learnedPruneMinSuperblocks: profile?.learnedPruneMinSuperblocks,
                                                 learnedPruneOverShare: profile?.interOverShare,
                                                 learnedPruneMinCoded: profile?.interMinCoded,
                                                 angleDeltasUpToShare: profile?.angleDeltasUpToShare,
                                                 interGateOverShare: profile?.interOverShare)
                    }
                }
            }
        }
        // a key frame's intra block copy hashes, while its analysis runs on the GPU
        var hashes: IbcHashes?
        if intraBlockCopy && copies.motion == nil {
            let h = try takeHashes()
            if p.is10Bit {
                p.withY16 { av1enc_ibc_hashes_compute_16(h.handle, $0.baseAddress, UInt32(p.width), UInt32(p.height)) }
            } else {
                p.withY { av1enc_ibc_hashes_compute(h.handle, $0.baseAddress, UInt32(p.width), UInt32(p.height)) }
            }
            hashes = h
        }
        return Pending(partition: partition, motion: copies.motion, searchesMotion: copies.candidates != nil,
                       motionSeconds: copies.seconds, qmap: qmap, hashes: hashes, refs: copies.refs, qindex: qindex, fast: fast,
                       closedLoop: closedLoop,
                       shiftCandidates: copies.candidates.map { $0.count / 2 } ?? -1)
    }

    private func finish(_ p: Picture, partition: AV1MetalEncoder.Partition, applied pre: Applied? = nil, motion sbMotionIn: [Int32]?,
                        searchesMotion: Bool,
                        refs: Refs?, qindex: Int, fast: Bool = false, closedLoopEffort: ClosedLoopEffort? = nil,
                        qmap: [UInt8]?, hashes: IbcHashes?, timing: Timing, started t0: Double, writingBefore: Writing?,
                        written: (@Sendable (Result<Frame, any Error>) -> Void)?) throws -> (Writing, Frame?) {
        var timing = timing
        if let hashes {  // (its closed loop's search takes them)
            av1enc_hybrid_use_ibc_hashes(cpu, hashes.handle)
            give(hashes)
        }
        (qmap ?? []).withUnsafeBufferPointer { av1enc_hybrid_set_sb_qindex(cpu, $0.baseAddress, $0.count) }
        var message = [CChar](repeating: 0, count: 256)
        let sbCols0 = (2 * ((p.width + 7) >> 3) + 15) >> 4, sbRows0 = (2 * ((p.height + 7) >> 3) + 15) >> 4
        // an inter frame: the copies, and the blocks with them
        var video = av1g_frame_params()
        var blocks = partition.blocks, lumaTx = partition.lumaTxTypes, inter: [av1g_block_inter] = []
        var sbMotion: [Int32] = []
        let reference = sbMotionIn != nil ? previous : nil
        if interFrames, reference == nil {
            slotPlanes = Array(repeating: [], count: 8)  // (a key frame: every slot holds it)
            slotPlanes16 = Array(repeating: [], count: 8)
        }
        if interFrames {
            video.video = 1
            video.sb128 = streamSB128 ? 1 : 0
            if let streamSize {
                (video.stream_width, video.stream_height) = (UInt16(streamSize.width), UInt16(streamSize.height))
            }
            if streamSB128, sbMotionIn == nil || reference == nil {
                // a key frame: its blocks in the 128×128 superblocks' decode order
                var outBlocks: UnsafePointer<av1g_block>?, outInter: UnsafePointer<av1g_block_inter>?, outTx: UnsafePointer<UInt8>?
                let n = partition.blocks.withUnsafeBufferPointer { b in
                    partition.lumaTxTypes.withUnsafeBufferPointer { t in
                        av1enc_motion_apply_ex(motion, nil, b.baseAddress, UInt32(b.count), gpuDecides ? t.baseAddress : nil, nil,
                                               Int32(p.width), Int32(p.height), 1, Int32(tiling.columnsLog2), Int32(tiling.rowsLog2),
                                               &outBlocks, &outInter, &outTx)
                    }
                }
                guard n > 0, let outBlocks, let outTx else { throw Failure.encode("128×128 order: no blocks") }
                blocks = Array(UnsafeBufferPointer(start: outBlocks, count: Int(n)))
                lumaTx = Array(UnsafeBufferPointer(start: outTx, count: Int(n)))
            }
            if reference != nil, let sbMotionIn {
                video.frame_type = UInt8(AV1G_FRAME_INTER)
                let refs = refs ?? Refs()
                if refs.keepsKey >= 0 {
                    if p.is10Bit {
                        slotPlanes16[refs.keepsKey] = previousDecoded16(width: p.width, height: p.height)
                    } else {
                        slotPlanes[refs.keepsKey] = previousDecoded(width: p.width, height: p.height)
                    }
                }
                video.ref_slot = UInt8(refs.last)
                let hasGolden = refs.golden > 0 && (p.is10Bit ? slotPlanes16[refs.golden - 1].count == 3 : slotPlanes[refs.golden - 1].count == 3)
                video.golden_slot = hasGolden ? UInt8(refs.golden) : 0
                timing.goldenRank = video.golden_slot != 0 ? refs.goldenRank : -1
                timing.goldenSlot = Int(video.golden_slot) - 1
                video.refresh_frame_flags = UInt8(refs.refresh)
                video.lf_inter_off = 1
                video.allow_screen_content_tools = 1
                video.cdf_from_ref = carriesCDFs ? 1 : 0
                // (the frame's: `motionSkip` decides it frame by frame)
                // (`newPictureEffort`'s, in a fast picture)
                let subpel = closedLoopEffort?.subpel ?? (fast ? newPictureEffort?.analysis.subpel : nil) ?? searchesSubpelMotion
                video.mv_precision = searchesMotion && subpel ? 1 : 0
                timing.searchedMotion = searchesMotion
                sbMotion = sbMotionIn
                let copies = (0..<(sbCols0 * sbRows0)).filter { sbMotion[3 * $0] != 0 }.count
                // (applied by the partition's reader, or here)
                let applied = try pre ?? apply(motion, sbMotion, to: partition, width: p.width, height: p.height)
                (blocks, inter, lumaTx) = (applied.blocks, applied.inter, applied.lumaTx)
                timing.searched = Double(applied.searchedArea) / Double(p.width * p.height)
                let nsb = sbCols0 * sbRows0
                timing.copied = Double(copies) / Double(nsb)
                timing.copiedGolden = Double((0..<nsb).filter { sbMotion[3 * $0] == 2 }.count) / Double(nsb)
                timing.shifted = Double((0..<nsb).filter { sbMotion[3 * $0] != 0 && (sbMotion[3 * $0 + 1] != 0 || sbMotion[3 * $0 + 2] != 0) }.count) / Double(nsb)
            }
        }
        if p.is10Bit {
            return try finish16(p, partition: partition, video: video, blocks: blocks, lumaTx: lumaTx, inter: inter,
                                sbMotion: sbMotion, sbMotionIn: sbMotionIn, reference: reference, refs: refs,
                                qindex: qindex, fast: fast, closedLoopEffort: closedLoopEffort,
                                sbCols0: sbCols0, sbRows0: sbRows0, timing: timing, started: t0,
                                writingBefore: writingBefore, written: written)
        }
        av1enc_hybrid_set_bit_depth(cpu, 8)
        // the filters read the analysis's padded source, and so does an inter frame's closed loop
        // (a key frame's pads its own, which the next picture's compares tiles with); a 4:4:4
        // picture's chroma not as the analysis read it (2×2 means) but at full size
        let sourceBuffers = p.chroma444 ? (partition.sourceChroma.count == 2 ? [partition.source[0]] + partition.sourceChroma : [])
            : (partition.source.count == 3 ? partition.source : [])
        let sourceStrides = p.chroma444 ? [Int](repeating: partition.sourceStrides.first ?? 0, count: 3) : partition.sourceStrides
        let analysisSource: [UnsafePointer<UInt8>?] = sourceBuffers.map { UnsafePointer($0.contents().assumingMemoryBound(to: UInt8.self)) }
        // (the CPU's filters, research, read the closed loop's own reconstruction and source)
        // (a 4:4:4 picture coded alone, a tile, has none: libaom's filters were worth −1 to +3 % on
        // the 4:4:4 tiles, BENCHMARKS "the hybrid's 4:4:4 tiles against libaom's", and ours aren't
        // measured there)
        let cpuFilters = postfilters && p.chroma444 && chroma444CPUFilters
        let gpuFilters = postfilters && !cpuFilters && (interFrames || !p.chroma444)
        let padded = reference != nil && sbMotionIn != nil && !cpuFilters ? analysisSource : []
        // a stream's reconstruction goes into the filters' buffers, which deblock it in place (an
        // inter frame's straight there, a key frame's copied)
        var geometry = av1g_frame_params()
        (geometry.width, geometry.height) = (UInt32(p.width), UInt32(p.height))
        if p.chroma444 { (geometry.version, geometry.chroma_format) = (UInt32(AV1G_DECISIONS_VERSION), UInt8(AV1G_CHROMA_444)) }
        var store = interFrames && gpuFilters ? try postfilter.reconstructionBuffers(params: geometry) : []
        var into: [UnsafeMutablePointer<UInt8>?] = store.map { $0.contents().assumingMemoryBound(to: UInt8.self) }
        // The previous picture where the filters left it is the closed loop's reference. Without
        // CDEF (qindex 32 and under, or `newPictureEffort`'s) that is the buffers they deblocked in
        // place, the ones this picture would be reconstructed into: the closed loop would predict
        // from samples it has overwritten, and a decoder wouldn't. It's reconstructed into the
        // filters' spare buffers instead, which they then deblock in place (they trade places).
        func aliases() -> Bool {
            reference != nil && previousOnGPU && postfilter.outputPlanes.contains { out in
                into.contains { $0.map { UnsafePointer($0) == out } == true }
            }
        }
        if !store.isEmpty, aliases() {
            store = try postfilter.spareReconstructionBuffers(params: geometry)
            into = store.map { $0.contents().assumingMemoryBound(to: UInt8.self) }
        }
        // (or, should the spare buffers be the reference too, it reads a copy taken first)
        let aliased = aliases()
        let ownReference = aliased ? previousDecoded(width: p.width, height: p.height) : []
        let refPlanes = ownReference.count == 3 ? ownReference : reference?.planes ?? []
        let gpuRef = reference != nil && previousOnGPU && ownReference.count != 3
            ? (postfilter.outputPlanes, postfilter.outputStrides) : reference != nil ? previousInCPU.map { ($0.planes, $0.strides) } : nil
        // a frame that swaps the slots keeps the previous picture as a long-term one (below): its
        // decoded planes, copied out of the filters' buffers beside the closed loop, which only
        // reads them (or the copy above)
        let swapsOut = refs.map { $0.swaps } == true && reference != nil
        let keeping: Later<[[UInt8]]>? = swapsOut && (previousOnGPU || previousInCPU != nil) && !aliased
            ? Later { [width = p.width, height = p.height] in self.previousDecoded(width: width, height: height) } : nil
        // per-picture closed-loop levers (`newPictureEffort` or fast key-frame effort), for this picture only
        let effort = closedLoopEffort ?? (fast ? newPictureEffort.map {
            ClosedLoopEffort(searchesTxTypes: $0.searchesTxTypes, usesRDOQ: $0.usesRDOQ,
                             rdoqMinCoefficients: $0.rdoqMinCoefficients, cdef: $0.cdef, subpel: $0.analysis.subpel)
        } : nil)
        if let effort {
            av1enc_hybrid_set_tx_search(cpu, effort.searchesTxTypes && searchesTxTypes ? 1 : 0, effort.searchesTxTypes && searchesTxTypes ? 1 : 0)
            av1enc_hybrid_set_rdoq(cpu, effort.usesRDOQ && usesRDOQ ? 1 : 0, rdoqInTrials ? 1 : 0, Int32(rdoqMinRange),
                                   Int32(effort.rdoqMinCoefficients ?? rdoqMinCoefficients))
        }
        Self.trace("closed loop start")
        av1enc_hybrid_set_chroma_444(cpu, p.chroma444 ? 1 : 0)
        // (palettes per picture: a 4:4:4 one's, or the stream's setting)
        av1enc_hybrid_set_palette(cpu, palette || (p.chroma444 && chroma444Palettes && !fast) ? 1 : 0)
        let rc = p.withY { y in
            p.withU { u in
                p.withV { v in
                    blocks.withUnsafeBufferPointer { blocks in
                        lumaTx.withUnsafeBufferPointer { types in
                            inter.withUnsafeBufferPointer { inter in
                                Self.reference(refPlanes, gpu: gpuRef, golden: video.golden_slot != 0 ? slotPlanes[Int(video.golden_slot) - 1] : [],
                                               width: p.width, chromaWidth: p.chromaSize.width) { ref in
                                    withUnsafePointer(to: video) { vp in
                                    av1enc_hybrid_closed_loop_ex(cpu, y.baseAddress, u.baseAddress, v.baseAddress, UInt32(p.width),
                                                                 UInt32(p.height), blocks.baseAddress, UInt32(blocks.count),
                                                                 gpuDecides ? types.baseAddress : nil,
                                                                 gpuDecides && partition.hasChroma && !(p.chroma444 && chroma444CPUChroma)
                                                                     ? Int32(AV1ENC_HYBRID_GIVEN_CHROMA) : 0,
                                                                 Int32(qindex), Int32(tiling.columnsLog2), Int32(tiling.rowsLog2),
                                                                 interFrames ? vp : nil, inter.isEmpty ? nil : inter.baseAddress,
                                                                 ref, padded.isEmpty ? nil : padded, into.isEmpty ? nil : into,
                                                                 &message, 256)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if effort != nil {
            av1enc_hybrid_set_tx_search(cpu, searchesTxTypes ? 1 : 0, searchesTxTypes ? 1 : 0)
            applyRDOQ()
        }
        guard rc == AV1G_OK, let record = av1enc_hybrid_record(cpu) else {
            throw Failure.encode("closed loop (\(rc)): \(String(decoding: message.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))")
        }
        Self.trace("closed loop end")
        timing.chroma = av1enc_hybrid_seconds(cpu, 0)
        timing.closedLoop = av1enc_hybrid_seconds(cpu, 1)
        // a frame that swaps the slots keeps the previous picture as a long-term one: its decoded
        // planes, before this one's filters overwrite them (and the slot this one goes into drops its)
        if let refs, swapsOut {
            slotPlanes[refs.last] = try keeping?.wait()
                ?? (ownReference.count == 3 ? ownReference : previousDecoded(width: p.width, height: p.height))
            slotPlanes[refs.refresh.trailingZeroBitCount] = []
        }
        let tileCount = (1 << max(0, tiling.columnsLog2)) * (1 << max(0, tiling.rowsLog2))
        timing.keptTiles = Double(av1enc_hybrid_reused_tiles(cpu)) / Double(tileCount)

        let t1 = CACurrentMediaTime()
        // a key frame with intra block copies has no post-filters (its reconstruction is its own, not
        // the filters' buffers)
        let copies = record.pointee.fp.allow_intrabc != 0
        if copies, let inter = record.pointee.inter {
            var area = 0
            for k in 0..<Int(record.pointee.n_blocks) where inter[k].is_inter != 0 {
                let size = AV1MetalEncoder.blockSizes[Int(record.pointee.blocks[k].bsize)]
                area += size.w * size.h
            }
            timing.intraCopied = Double(area) / Double(p.width * p.height)
        }
        var recon: [UnsafePointer<UInt8>] = [], source: [UnsafePointer<UInt8>] = [], strides: [Int] = []
        let ownSource = analysisSource.isEmpty
        for plane in 0..<3 {
            var stride: Int32 = 0
            guard let r = store.isEmpty || copies ? av1enc_hybrid_recon(cpu, Int32(plane)) : UnsafePointer(into[plane]),
                  let s = ownSource ? av1enc_hybrid_source(cpu, Int32(plane), &stride) : analysisSource[plane]
            else { throw Failure.encode("no reconstruction") }
            recon.append(r)
            source.append(s)
            strides.append(ownSource ? Int(stride) : sourceStrides[plane])
        }
        let n = Int(record.pointee.n_blocks)
        guard gpuFilters, !copies else {
            // (a stream with post-filters keeps CDEF on in its sequence header, for its inter frames)
            filtered()  // (none on the GPU)
            let ended = try writingBefore?.end()  // (the writer's state, back for this write)
            // (the CPU's filters take the GPU's CDEF rule: off with `usesCDEF`, and in a fast picture
            // with its closed-loop effort's `cdef`)
            av1enc_hybrid_set_postfilter_cpu_cdef(cpu, usesCDEF && (effort?.cdef ?? true) ? 1 : 0)
            let filtered = cpuFilters && !copies ? try cpuFiltered(p, sbCols: sbCols0, sbRows: sbRows0) : nil
            // (a 4:4:4 stream's reference without its planes copied out: the closed loop's own)
            let inPlace = p.chroma444 && interFrames && !returnsPlanes && filtered == nil && !copies && store.isEmpty
            let frame = try write(p, record: record, recon: recon, sequenceCDEF: postfilters && interFrames,
                                  filtered: filtered, cropsPlanes: !inPlace, timing: timing, t0: t0, t1: t1)
            filteredLast = false
            if inPlace {
                let paddedWidth = 2 * ((p.width + 7) >> 3) * 4
                remember(p, [], sbMotion, inCPU: (recon, [paddedWidth, paddedWidth, paddedWidth]))
            } else {
                remember(p, frame.planes, sbMotion)
            }
            written?(.success(frame))
            return (Writing(frame), ended)
        }
        var changed = [UInt8](repeating: 1, count: sbCols0 * sbRows0)
        var direct: [UInt8]?
        let known: Bool
        if reference != nil {
            var d = [UInt8](repeating: 0, count: sbCols0 * sbRows0)
            // (only on the previous picture's GPU filtering: one filtered otherwise, or not at all, left
            // an older picture's output in the filters' buffers)
            known = reusesAnalysis && filteredLast
                && Self.filterRegions(now: sbMotion, before: previous?.motion ?? [], sbCols: sbCols0,
                                      sbRows: sbRows0, changed: &changed, direct: &d)
            direct = d
        } else {
            known = reusesAnalysis && filteredLast
                && av1enc_hybrid_changed_superblocks(cpu, &changed, Int32(sbCols0), Int32(sbRows0)) != 0
        }
        // (true again once the search has filtered this picture: one that throws leaves the filters'
        // buffers no picture's the next can take regions of)
        filteredLast = false
        Self.trace("filters start")
        // (the analyses ordered behind these filters start as their GPU work ends: `filtered`
        // raises the gate the same, once they're done on the CPU too)
        postfilter.signalsWhenDone = (metal.gate, filtersDone + 1)
        Self.trace("filters signal \(filtersDone + 1)")
        defer { postfilter.signalsWhenDone = nil }
        let search = try postfilter.search(params: record.pointee.fp,
                                           blocks: UnsafeBufferPointer(start: record.pointee.blocks, count: n),
                                           planes: recon, source: source, sourceStrides: strides,
                                           sourceBuffers: ownSource ? nil : sourceBuffers,
                                           changed: known ? changed : nil, direct: known ? direct : nil,
                                           lfZero: inter.isEmpty ? nil : (0..<n).map { record.pointee.inter[$0].is_inter != 0 ? 3 : 0 },
                                           cropsOutput: returnsPlanes, cdef: usesCDEF && (effort?.cdef ?? true))
        filteredLast = true
        let sbCols = sbCols0
        let t2 = CACurrentMediaTime()
        Self.trace("filters end")
        filtered()
        timing.filters = t2 - t1
        timing.filtered = postfilter.lastFilteredShare
        timing.filtersGPU = postfilter.lastGPUSeconds

        remember(p, search.planes, sbMotion)
        // (mostly-new inter frames only: the others don't feed the Host's policy)
        if measuresLumaError, reference != nil, 1 - timing.copied - timing.copiedGolden > 0.5 {
            timing.lumaMSE = decodedLumaMSE(p, search.planes)
        }
        // the previous picture's write ran beside this closed loop and these filters: taken back
        // now, before this one's begins
        let ended = try writingBefore?.end()
        let writing = try Writing(cpu: cpu, search: search, sbCols: sbCols, flags: headerFlags(search.params), timing: timing,
                                  t0: t0, t2: t2, written: written)
        return (writing, ended)
    }

    /// The writer's flags for a frame: an inter frame of a stream without its sequence header.
    private func headerFlags(_ fp: av1g_frame_params) -> UInt32 {
        omitsSequenceHeaders && fp.frame_type == UInt8(AV1G_FRAME_INTER) ? UInt32(AV1G_ENC_NO_SEQ_HEADER) : 0
    }

    /// Each frame's luma error against its source (`Timing.lumaMSE`), from its decoded picture
    /// (the filters' output), every 8th row: what a picture's coding loses, which the Host's
    /// reduced frames weigh their resampling's loss against. Off by default.
    public var measuresLumaError = false

    /// `Timing.lumaMSE`'s: the decoded luma (`planes`' when returned, else the filters' buffers)
    /// against `p`'s, every 8th row.
    private func decodedLumaMSE(_ p: Picture, _ planes: [[UInt8]]) -> Double {
        let (w, h) = (p.width, p.height)
        let fromGPU = planes.isEmpty && !postfilter.outputPlanes.isEmpty
        guard fromGPU || planes.first?.count == w * h, p.yCount == w * h, h > 0 else { return -1 }
        let stride = fromGPU ? postfilter.outputStrides[0] : w
        var sum: UInt64 = 0, rows = 0
        p.withY { src in
            func measure(_ d: UnsafePointer<UInt8>) {
                for r in Swift.stride(from: 0, to: h, by: 8) {
                    let a = src.baseAddress! + r * w, b = d + r * stride
                    var row: UInt32 = 0
                    for c in 0..<w {
                        let e = Int32(a[c]) - Int32(b[c])
                        row &+= UInt32(e * e)
                    }
                    sum &+= UInt64(row)
                    rows += 1
                }
            }
            if fromGPU { measure(postfilter.outputPlanes[0]) } else { planes[0].withUnsafeBufferPointer { measure($0.baseAddress!) } }
        }
        return rows == 0 ? -1 : Double(sum) / Double(rows * w)
    }

    /// The picture the next inter frame references.
    private func remember(_ p: Picture, _ planes: [[UInt8]], planes16: [[UInt16]] = [], _ sbMotion: [Int32],
                          inCPU: ([UnsafePointer<UInt8>], [Int])? = nil) {
        previous = interFrames ? (p, planes, planes16, sbMotion) : nil
        previousInCPU = interFrames ? inCPU.map { (planes: $0.0, strides: $0.1) } : nil
        previousOnGPU = interFrames && (p.is10Bit ? planes16.isEmpty : planes.isEmpty) && inCPU == nil
    }

    /// 10-bit `finish` path: runs 10-bit CPU closed loop (`av1enc_hybrid_closed_loop_ex_16`) and
    /// 10-bit Metal post-filters (`postfilter.search16`) directly on `partition.source16`.
    private func finish16(_ p: Picture, partition: AV1MetalEncoder.Partition, video: av1g_frame_params,
                          blocks: [av1g_block], lumaTx: [UInt8], inter: [av1g_block_inter],
                          sbMotion: [Int32], sbMotionIn: [Int32]?,
                          reference: (source: Picture, planes: [[UInt8]], planes16: [[UInt16]], motion: [Int32])?,
                          refs: Refs?, qindex: Int, fast: Bool, closedLoopEffort: ClosedLoopEffort?,
                          sbCols0: Int, sbRows0: Int, timing timingIn: Timing, started t0: Double,
                          writingBefore: Writing?,
                          written: (@Sendable (Result<Frame, any Error>) -> Void)?) throws -> (Writing, Frame?) {
        var timing = timingIn
        var message = [CChar](repeating: 0, count: 256)
        let sourceBuffers = partition.source16.count == 3 ? partition.source16 : []
        let sourceStrides = partition.sourceStrides16
        let analysisSource: [UnsafePointer<UInt16>?] = sourceBuffers.map { UnsafePointer($0.contents().assumingMemoryBound(to: UInt16.self)) }
        let gpuFilters = postfilters
        let padded = reference != nil && sbMotionIn != nil ? analysisSource : []
        var geometry = av1g_frame_params()
        geometry.version = UInt32(AV1G_DECISIONS_VERSION)
        (geometry.width, geometry.height) = (UInt32(p.width), UInt32(p.height))
        geometry.bit_depth = 10
        var store = interFrames && gpuFilters ? try postfilter.reconstructionBuffers(params: geometry) : []
        var into: [UnsafeMutablePointer<UInt16>?] = store.map { $0.contents().assumingMemoryBound(to: UInt16.self) }
        func aliases() -> Bool {
            reference != nil && previousOnGPU && postfilter.outputPlanes16.contains { out in
                into.contains { $0.map { UnsafePointer($0) == out } == true }
            }
        }
        if !store.isEmpty, aliases() {
            store = try postfilter.spareReconstructionBuffers(params: geometry)
            into = store.map { $0.contents().assumingMemoryBound(to: UInt16.self) }
        }
        let aliased = aliases()
        let ownReference = aliased ? previousDecoded16(width: p.width, height: p.height) : []
        let refPlanes = ownReference.count == 3 ? ownReference : reference?.planes16 ?? []
        let gpuRef = reference != nil && previousOnGPU && ownReference.count != 3
            ? (postfilter.outputPlanes16, postfilter.outputStrides) : nil
        let swapsOut = refs.map { $0.swaps } == true && reference != nil
        let keeping: Later<[[UInt16]]>? = swapsOut && previousOnGPU && !aliased
            ? Later { [width = p.width, height = p.height] in self.previousDecoded16(width: width, height: height) } : nil
        let effort = closedLoopEffort ?? (fast ? newPictureEffort.map {
            ClosedLoopEffort(searchesTxTypes: $0.searchesTxTypes, usesRDOQ: $0.usesRDOQ,
                             rdoqMinCoefficients: $0.rdoqMinCoefficients, cdef: $0.cdef, subpel: $0.analysis.subpel)
        } : nil)
        if let effort {
            av1enc_hybrid_set_tx_search(cpu, effort.searchesTxTypes && searchesTxTypes ? 1 : 0, effort.searchesTxTypes && searchesTxTypes ? 1 : 0)
            av1enc_hybrid_set_rdoq(cpu, effort.usesRDOQ && usesRDOQ ? 1 : 0, rdoqInTrials ? 1 : 0, Int32(rdoqMinRange),
                                   Int32(effort.rdoqMinCoefficients ?? rdoqMinCoefficients))
        }
        Self.trace("closed loop 16 start")
        av1enc_hybrid_set_bit_depth(cpu, 10)
        av1enc_hybrid_set_chroma_444(cpu, 0)
        av1enc_hybrid_set_palette(cpu, palette ? 1 : 0)
        let rc = p.withY16 { y in
            p.withU16 { u in
                p.withV16 { v in
                    blocks.withUnsafeBufferPointer { blocks in
                        lumaTx.withUnsafeBufferPointer { types in
                            inter.withUnsafeBufferPointer { inter in
                                Self.reference16(refPlanes, gpu: gpuRef, golden: video.golden_slot != 0 ? slotPlanes16[Int(video.golden_slot) - 1] : [],
                                                 width: p.width, chromaWidth: p.chromaSize.width) { ref in
                                    withUnsafePointer(to: video) { vp in
                                        av1enc_hybrid_closed_loop_ex_16(cpu, y.baseAddress, u.baseAddress, v.baseAddress, UInt32(p.width),
                                                                        UInt32(p.height), blocks.baseAddress, UInt32(blocks.count),
                                                                        gpuDecides ? types.baseAddress : nil,
                                                                        gpuDecides && partition.hasChroma ? Int32(AV1ENC_HYBRID_GIVEN_CHROMA) : 0,
                                                                        Int32(qindex), Int32(tiling.columnsLog2), Int32(tiling.rowsLog2),
                                                                        interFrames ? vp : nil, inter.isEmpty ? nil : inter.baseAddress,
                                                                        ref, padded.isEmpty ? nil : padded, into.isEmpty ? nil : into,
                                                                        &message, 256)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if effort != nil {
            av1enc_hybrid_set_tx_search(cpu, searchesTxTypes ? 1 : 0, searchesTxTypes ? 1 : 0)
            applyRDOQ()
        }
        guard rc == AV1G_OK, let record = av1enc_hybrid_record(cpu) else {
            throw Failure.encode("closed loop 16 (\(rc)): \(String(decoding: message.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))")
        }
        Self.trace("closed loop 16 end")
        timing.chroma = av1enc_hybrid_seconds(cpu, 0)
        timing.closedLoop = av1enc_hybrid_seconds(cpu, 1)
        if let refs, swapsOut {
            slotPlanes16[refs.last] = try keeping?.wait()
                ?? (ownReference.count == 3 ? ownReference : previousDecoded16(width: p.width, height: p.height))
            slotPlanes16[refs.refresh.trailingZeroBitCount] = []
        }
        let tileCount = (1 << max(0, tiling.columnsLog2)) * (1 << max(0, tiling.rowsLog2))
        timing.keptTiles = Double(av1enc_hybrid_reused_tiles(cpu)) / Double(tileCount)

        let t1 = CACurrentMediaTime()
        let copies = record.pointee.fp.allow_intrabc != 0
        if copies, let inter = record.pointee.inter {
            var area = 0
            for k in 0..<Int(record.pointee.n_blocks) where inter[k].is_inter != 0 {
                let size = AV1MetalEncoder.blockSizes[Int(record.pointee.blocks[k].bsize)]
                area += size.w * size.h
            }
            timing.intraCopied = Double(area) / Double(p.width * p.height)
        }
        var recon: [UnsafePointer<UInt16>] = [], source: [UnsafePointer<UInt16>] = [], strides: [Int] = []
        let ownSource = analysisSource.isEmpty
        for plane in 0..<3 {
            var stride: Int32 = 0
            guard let r = store.isEmpty || copies ? av1enc_hybrid_recon_16(cpu, Int32(plane)) : UnsafePointer(into[plane]),
                  let s = ownSource ? av1enc_hybrid_source_16(cpu, Int32(plane), &stride) : analysisSource[plane]
            else { throw Failure.encode("no 10-bit reconstruction") }
            recon.append(r)
            source.append(s)
            strides.append(ownSource ? Int(stride) : sourceStrides[plane])
        }
        let n = Int(record.pointee.n_blocks)
        guard gpuFilters, !copies else {
            filtered()
            let ended = try writingBefore?.end()
            let frame = try write16(p, record: record, recon: recon, sequenceCDEF: postfilters && interFrames,
                                    cropsPlanes: true, timing: timing, t0: t0, t1: t1)
            filteredLast = false
            remember(p, [], planes16: frame.planes16, sbMotion)
            written?(.success(frame))
            return (Writing(frame), ended)
        }
        var changed = [UInt8](repeating: 1, count: sbCols0 * sbRows0)
        var direct: [UInt8]?
        let known: Bool
        if reference != nil {
            var d = [UInt8](repeating: 0, count: sbCols0 * sbRows0)
            known = reusesAnalysis && filteredLast
                && Self.filterRegions(now: sbMotion, before: previous?.motion ?? [], sbCols: sbCols0,
                                      sbRows: sbRows0, changed: &changed, direct: &d)
            direct = d
        } else {
            known = reusesAnalysis && filteredLast
                && av1enc_hybrid_changed_superblocks(cpu, &changed, Int32(sbCols0), Int32(sbRows0)) != 0
        }
        filteredLast = false
        Self.trace("filters 16 start")
        postfilter.signalsWhenDone = (metal.gate, filtersDone + 1)
        Self.trace("filters signal \(filtersDone + 1)")
        defer { postfilter.signalsWhenDone = nil }
        let search = try postfilter.search16(params: record.pointee.fp,
                                             blocks: UnsafeBufferPointer(start: record.pointee.blocks, count: n),
                                             planes: recon, source: source, sourceStrides: strides,
                                             sourceBuffers: ownSource ? nil : sourceBuffers,
                                             changed: known ? changed : nil, direct: known ? direct : nil,
                                             lfZero: inter.isEmpty ? nil : (0..<n).map { record.pointee.inter[$0].is_inter != 0 ? 3 : 0 },
                                             cropsOutput: returnsPlanes, cdef: usesCDEF && (effort?.cdef ?? true))
        filteredLast = true
        let t2 = CACurrentMediaTime()
        Self.trace("filters 16 end")
        filtered()
        timing.filters = t2 - t1
        timing.filtered = postfilter.lastFilteredShare
        timing.filtersGPU = postfilter.lastGPUSeconds

        remember(p, [], planes16: search.planes16, sbMotion)
        if measuresLumaError, reference != nil, 1 - timing.copied - timing.copiedGolden > 0.5 {
            timing.lumaMSE = decodedLumaMSE16(p, search.planes16)
        }
        let ended = try writingBefore?.end()
        let writing = try Writing(cpu: cpu, search: search, sbCols: sbCols0, flags: headerFlags(search.params), timing: timing,
                                  t0: t0, t2: t2, written: written)
        return (writing, ended)
    }

    private func decodedLumaMSE16(_ p: Picture, _ planes16: [[UInt16]]) -> Double {
        let (w, h) = (p.width, p.height)
        let fromGPU = planes16.isEmpty && !postfilter.outputPlanes16.isEmpty
        guard fromGPU || planes16.first?.count == w * h, p.yCount == w * h, h > 0 else { return -1 }
        let stride = fromGPU ? postfilter.outputStrides[0] : w
        var sum: UInt64 = 0, rows = 0
        p.withY16 { src in
            func measure(_ d: UnsafePointer<UInt16>) {
                for r in Swift.stride(from: 0, to: h, by: 8) {
                    let a = src.baseAddress! + r * w, b = d + r * stride
                    var row: UInt64 = 0
                    for c in 0..<w {
                        let e = Int32(a[c]) - Int32(b[c])
                        row &+= UInt64(e * e)
                    }
                    sum &+= row
                    rows += 1
                }
            }
            if fromGPU { measure(postfilter.outputPlanes16[0]) } else { planes16[0].withUnsafeBufferPointer { measure($0.baseAddress!) } }
        }
        // Scaled to 8-bit MSE units (/ 16.0)
        return rows == 0 ? -1 : Double(sum) / Double(rows * w * 16)
    }

    /// Per 64×64 of an inter frame, how the post-filters treat it. `changed`: the coded ones
    /// (intra blocks). `direct`: copies that differ from the previous picture's output, whose
    /// filtered samples are their reconstruction unless an intra block is next to them (a coded
    /// 64×64 around them, which `changed` covers). The rest are the previous picture's: copies at
    /// no motion now that were copies in the previous picture (an inter frame's decisions in
    /// `before`) with no coded 64×64 around them then (deblocking an edge with an intra block
    /// changes both sides, and the copy now holds that). False when the previous picture wasn't
    /// an inter frame.
    static func filterRegions(now: [Int32], before: [Int32], sbCols: Int, sbRows: Int,
                              changed: inout [UInt8], direct: inout [UInt8]) -> Bool {
        let nsb = sbCols * sbRows
        guard now.count == 3 * nsb, before.count == 3 * nsb else { return false }
        for r in 0..<sbRows {
            for c in 0..<sbCols {
                let s = r * sbCols + c
                guard now[3 * s] != 0 else {
                    (changed[s], direct[s]) = (1, 0)
                    continue
                }
                var same = now[3 * s] == 1 && now[3 * s + 1] == 0 && now[3 * s + 2] == 0
                for dr in -1...1 where same {
                    for dc in -1...1 where r + dr >= 0 && r + dr < sbRows && c + dc >= 0 && c + dc < sbCols {
                        if before[3 * ((r + dr) * sbCols + c + dc)] == 0 { same = false }
                    }
                }
                (changed[s], direct[s]) = (0, same ? 0 : 1)
            }
        }
        return true
    }

    /// A picture's planes as C pointers.
    static func planes<R>(_ p: Picture, _ body: ([UnsafePointer<UInt8>?]) throws -> R) rethrows -> R {
        try p.withY { y in
            try p.withU { u in
                try p.withV { v in try body([y.baseAddress, u.baseAddress, v.baseAddress]) }
            }
        }
    }

    /// Pictures' planes as C pointers, three each, in order.
    static func planes<R>(_ ps: ArraySlice<Picture>, _ before: [UnsafePointer<UInt8>?] = [],
                          _ body: ([UnsafePointer<UInt8>?]) throws -> R) rethrows -> R {
        guard let first = ps.first else { return try body(before) }
        return try planes(first) { try planes(ps.dropFirst(), before + $0, body) }
    }

    static func planes16<R>(_ p: Picture, _ body: ([UnsafePointer<UInt16>?]) throws -> R) rethrows -> R {
        try p.withY16 { y in
            try p.withU16 { u in
                try p.withV16 { v in try body([y.baseAddress, u.baseAddress, v.baseAddress]) }
            }
        }
    }

    static func planes16<R>(_ ps: ArraySlice<Picture>, _ before: [UnsafePointer<UInt16>?] = [],
                            _ body: ([UnsafePointer<UInt16>?]) throws -> R) rethrows -> R {
        guard let first = ps.first else { return try body(before) }
        return try planes16(first) { try planes16(ps.dropFirst(), before + $0, body) }
    }

    static func reference16<R>(_ planes: [[UInt16]], gpu: ([UnsafePointer<UInt16>], [Int])?, golden: [[UInt16]] = [],
                               width: Int, chromaWidth: Int? = nil, _ body: (UnsafePointer<av1g_ref_planes_16>?) -> R) -> R {
        let cw = Int32(chromaWidth ?? (width + 1) / 2)
        func tight(_ q: [[UInt16]], _ body: (av1g_ref_planes_16) -> R) -> R {
            q[0].withUnsafeBufferPointer { y in
                q[1].withUnsafeBufferPointer { u in
                    q[2].withUnsafeBufferPointer { v in
                        var r = av1g_ref_planes_16()
                        r.plane = (y.baseAddress, u.baseAddress, v.baseAddress)
                        r.stride = (Int32(width), cw, cw)
                        return body(r)
                    }
                }
            }
        }
        func with(_ last: av1g_ref_planes_16) -> R {
            guard golden.count == 3 else { return withUnsafePointer(to: last) { body($0) } }
            return tight(golden) { g in [last, g].withUnsafeBufferPointer { body($0.baseAddress) } }
        }
        if let (p, s) = gpu, p.count == 3, s.count == 3 {
            var r = av1g_ref_planes_16()
            r.plane = (p[0], p[1], p[2])
            r.stride = (Int32(s[0]), Int32(s[1]), Int32(s[2]))
            return with(r)
        }
        guard planes.count == 3 else { return body(nil) }
        return tight(planes) { with($0) }
    }

    /// The reference picture (cropped planes, tight; chroma `chromaWidth` wide, by default half
    /// `width` rounded up) as av1g_ref_planes; nil when there's none. With `golden` (tight
    /// planes), two: the reference's, then GOLDEN_FRAME's.
    static func reference<R>(_ planes: [[UInt8]], gpu: ([UnsafePointer<UInt8>], [Int])?, golden: [[UInt8]] = [],
                             width: Int, chromaWidth: Int? = nil, _ body: (UnsafePointer<av1g_ref_planes>?) -> R) -> R {
        let cw = Int32(chromaWidth ?? (width + 1) / 2)
        func tight(_ q: [[UInt8]], _ body: (av1g_ref_planes) -> R) -> R {
            q[0].withUnsafeBufferPointer { y in
                q[1].withUnsafeBufferPointer { u in
                    q[2].withUnsafeBufferPointer { v in
                        var r = av1g_ref_planes()
                        r.plane = (y.baseAddress, u.baseAddress, v.baseAddress)
                        r.stride = (Int32(width), cw, cw)
                        return body(r)
                    }
                }
            }
        }
        func with(_ last: av1g_ref_planes) -> R {
            guard golden.count == 3 else { return withUnsafePointer(to: last) { body($0) } }
            return tight(golden) { g in [last, g].withUnsafeBufferPointer { body($0.baseAddress) } }
        }
        if let (p, s) = gpu, p.count == 3, s.count == 3 {
            var r = av1g_ref_planes()
            r.plane = (p[0], p[1], p[2])
            r.stride = (Int32(s[0]), Int32(s[1]), Int32(s[2]))
            return with(r)
        }
        guard planes.count == 3 else { return body(nil) }
        return tight(planes) { with($0) }
    }

    /// The previous picture's decoded planes, tight (a copy of the filters' buffers when they
    /// hold them).
    private func previousDecoded(width: Int, height: Int) -> [[UInt8]] {
        let inCPU = previousInCPU
        guard previousOnGPU || inCPU != nil else { return previous?.planes ?? [] }
        let p = inCPU?.planes ?? postfilter.outputPlanes, s = inCPU?.strides ?? postfilter.outputStrides
        guard p.count == 3, s.count == 3 else { return [] }
        let full = previous?.source.chroma444 == true
        return (0..<3).map { k in
            let (w, h) = k == 0 || full ? (width, height) : ((width + 1) / 2, (height + 1) / 2)
            var out = [UInt8](repeating: 0, count: w * h)
            out.withUnsafeMutableBufferPointer { o in
                for row in 0..<h { (o.baseAddress! + row * w).update(from: p[k] + row * s[k], count: w) }
            }
            return out
        }
    }

    private func previousDecoded16(width: Int, height: Int) -> [[UInt16]] {
        guard previousOnGPU else { return previous?.planes16 ?? [] }
        let p = postfilter.outputPlanes16, s = postfilter.outputStrides
        guard p.count == 3, s.count == 3 else { return [] }
        return (0..<3).map { k in
            let (w, h) = k == 0 ? (width, height) : ((width + 1) / 2, (height + 1) / 2)
            var out = [UInt16](repeating: 0, count: w * h)
            out.withUnsafeMutableBufferPointer { o in
                for row in 0..<h { (o.baseAddress! + row * w).update(from: p[k] + row * s[k], count: w) }
            }
            return out
        }
    }

    /// A picture post-filtered on the CPU (`chroma444CPUFilters`): its parameters, each 64×64's
    /// cdef_idx and the filtered planes (cropped).
    private struct CPUFiltered {
        var params: av1g_frame_params
        var superblockCDEF: [Int8]
        var planes: [[UInt8]]
        var seconds: Double
    }

    /// The last closed loop's picture post-filtered on the CPU (`av1enc_hybrid_postfilter_cpu`).
    private func cpuFiltered(_ p: Picture, sbCols: Int, sbRows: Int) throws -> CPUFiltered {
        let t0 = CACurrentMediaTime()
        let (cw, ch) = p.chromaSize
        var (py, pu, pv) = ([UInt8](repeating: 0, count: p.width * p.height), [UInt8](repeating: 0, count: cw * ch),
                            [UInt8](repeating: 0, count: cw * ch))
        var params = av1g_frame_params()
        var sb = [Int8](repeating: -1, count: sbCols * sbRows)
        var message = [CChar](repeating: 0, count: 256)
        let strides: [Int32] = [Int32(p.width), Int32(cw), Int32(cw)]
        let lens = [py.count, pu.count, pv.count]
        let rc = py.withUnsafeMutableBufferPointer { y in
            pu.withUnsafeMutableBufferPointer { u in
                pv.withUnsafeMutableBufferPointer { v in
                    [y.baseAddress, u.baseAddress, v.baseAddress].withUnsafeBufferPointer { out in
                        av1enc_hybrid_postfilter_cpu(cpu, out.baseAddress, strides, lens, &params, &sb, sb.count, &message, 256)
                    }
                }
            }
        }
        guard rc == AV1G_OK else {
            throw Failure.encode("CPU filters (\(rc)): \(String(decoding: message.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))")
        }
        return CPUFiltered(params: params, superblockCDEF: sb, planes: [py, pu, pv], seconds: CACurrentMediaTime() - t0)
    }

    /// The picture without post-filters: the record's parameters (no deblocking, no CDEF) and the
    /// reconstruction, cropped. `sequenceCDEF`: the sequence header enables CDEF all the same (a
    /// frame with intra block copies, which codes none, of a stream whose other frames filter).
    /// Or `filtered`'s, filtered on the CPU.
    private func write(_ p: Picture, record: UnsafeMutablePointer<av1g_decision_record>, recon: [UnsafePointer<UInt8>],
                       sequenceCDEF: Bool, filtered: CPUFiltered? = nil, cropsPlanes: Bool = true, timing: Timing,
                       t0: Double, t1: Double) throws -> Frame {
        var timing = timing
        var params = record.pointee.fp
        params.loop_filter_level = (0, 0, 0, 0)
        params.enable_cdef = sequenceCDEF && params.allow_intrabc != 0 ? 1 : 0
        params.cdef_bits = 0
        if let filtered { params = filtered.params }
        var message = [CChar](repeating: 0, count: 256)
        var bytes: UnsafeMutablePointer<UInt8>?
        var size = 0
        let sbCols = (2 * ((p.width + 7) >> 3) + 15) >> 4
        let wrc = (filtered?.superblockCDEF ?? []).withUnsafeBufferPointer { sb in
            av1enc_hybrid_write_ex(cpu, &params, filtered == nil ? nil : sb.baseAddress, filtered == nil ? 0 : Int32(sbCols),
                                   headerFlags(params), &bytes, &size, &message, 256)
        }
        guard wrc == AV1G_OK, let bytes else {
            throw Failure.encode("writer (\(wrc)): \(String(decoding: message.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))")
        }
        defer { free(bytes) }
        let obu = Array(UnsafeBufferPointer(start: bytes, count: size))
        let paddedWidth = 2 * ((p.width + 7) >> 3) * 4
        let planes = filtered?.planes ?? (!cropsPlanes ? [] : (0..<3).map { plane -> [UInt8] in
            let w = plane == 0 ? p.width : p.chromaSize.width, h = plane == 0 ? p.height : p.chromaSize.height
            let stride = plane == 0 || p.chroma444 ? paddedWidth : paddedWidth / 2
            return [UInt8](unsafeUninitializedCapacity: w * h) { d, count in
                for row in 0..<h { (d.baseAddress! + row * w).update(from: recon[plane] + row * stride, count: w) }
                count = w * h
            }
        })
        let t3 = CACurrentMediaTime()
        timing.filters = filtered?.seconds ?? 0
        timing.writer = t3 - t1 - timing.filters
        timing.wall = t3 - t0
        return Frame(obu: obu, planes: planes, params: params, timing: timing)
    }

    private func write16(_ p: Picture, record: UnsafeMutablePointer<av1g_decision_record>, recon: [UnsafePointer<UInt16>],
                         sequenceCDEF: Bool, cropsPlanes: Bool, timing: Timing,
                         t0: Double, t1: Double) throws -> Frame {
        var timing = timing
        var params = record.pointee.fp
        params.loop_filter_level = (0, 0, 0, 0)
        params.enable_cdef = sequenceCDEF && params.allow_intrabc != 0 ? 1 : 0
        params.cdef_bits = 0
        var message = [CChar](repeating: 0, count: 256)
        var bytes: UnsafeMutablePointer<UInt8>?
        var size = 0
        let wrc = av1enc_hybrid_write_ex(cpu, &params, nil, 0, headerFlags(params), &bytes, &size, &message, 256)
        guard wrc == AV1G_OK, let bytes else {
            throw Failure.encode("writer 16 (\(wrc)): \(String(decoding: message.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))")
        }
        defer { free(bytes) }
        let obu = Array(UnsafeBufferPointer(start: bytes, count: size))
        let paddedWidth = 2 * ((p.width + 7) >> 3) * 4
        let planes16 = !cropsPlanes ? [] : (0..<3).map { plane -> [UInt16] in
            let w = plane == 0 ? p.width : p.chromaSize.width, h = plane == 0 ? p.height : p.chromaSize.height
            let stride = plane == 0 ? paddedWidth : paddedWidth / 2
            return [UInt16](unsafeUninitializedCapacity: w * h) { d, count in
                for row in 0..<h { (d.baseAddress! + row * w).update(from: recon[plane] + row * stride, count: w) }
                count = w * h
            }
        }
        let t3 = CACurrentMediaTime()
        timing.filters = 0
        timing.writer = t3 - t1
        timing.wall = t3 - t0
        return Frame(obu: obu, planes: [], planes16: planes16, params: params, timing: timing)
    }
}
