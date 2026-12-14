public import AV1Core
internal import AV1Encoder
internal import Foundation
public import Metal
internal import QuartzCore

/// av1gpu's AV1 intra encoder, on Metal (research; DESIGN doesn't cover it
/// yet): the open-loop analysis of every block shape, the partition DP, and
/// the closed loop, which decides every block's modes and coefficients and
/// reconstructs it exactly as a decoder will. Its output is a DecisionRecord
/// for av1core's writer.
///
/// Confined to its caller's queue, like the engines of the pixel path (§8.8):
/// one picture at a time, no actors.
///
/// ## Deviations
/// - av1gpu batches many pictures per dispatch for throughput; this encodes
///   one picture per call, the shape of a live frame.
/// - The per-superblock outputs are packed into the record on the CPU, not by
///   k_pack, and no post-filters, delta-q or quantizer matrices yet.
public final class AV1MetalEncoder: @unchecked Sendable {
    public enum Failure: Error, CustomStringConvertible {
        case metal(String)
        case record(String)

        public var description: String {
            switch self { case let .metal(m), let .record(m): m }
        }
    }

    /// A picture's blocks in decode order (tiles, then superblocks, then
    /// decode_partition's pre-order), with their sizes and positions set, and
    /// the analysis's luma mode and angle delta for each.
    public struct Partition {
        public var blocks: [av1g_block]
        /// Each block's luma tx type, from the analysis (for its largest tx size).
        public var lumaTxTypes: [UInt8]
        /// Whether `blocks` carry chroma decisions too (`decidesLeaves`).
        public var hasChroma: Bool
        public var tiles: av1g_tiles
        /// An inter frame's (`beginPartition(motion:)`): every block's motion, parallel to
        /// `blocks` (an inter block's intra fields are 0); empty otherwise.
        public var inter: [av1g_block_inter] = []
        /// With `dumpsTrainingData`: per SB (raster) GP_DP_DEBUG floats, as k_dp writes them.
        public var nodeCosts: [Float] = []
        /// With `dumpsTrainingData`: per analyzed shape (bsize), its grid and each block's best
        /// luma candidate (GpBlockRes.cand[0]: mode << 3 | delta + 3; 255: none).
        public var blockModes: [(shape: Int, columns: Int, rows: Int, modes: [UInt8])] = []
        /// The source the analysis read (`beginPartition`'s): Y, U and V padded to whole 64×64s
        /// by edge replication, rows `sourceStrides` apart. It's the encoder's until the next
        /// picture's partition is read (or, read with `wait(keepsSource: false)`, until the caller
        /// hands the next one to `keepSource`), and then goes back to its pool (the picture after
        /// next reuses it), so the caller may read it until then.
        public var source: [any MTLBuffer] = []
        public var sourceStrides: [Int] = []
        /// A 4:4:4 picture's (`beginPartition(chroma444:)`): its U and V at full size, padded as Y is
        /// (rows `sourceStrides[0]` apart), from which the GPU made `source`'s, their 2×2 means
        /// (where the analysis ran: one that kept every SB's left `source`'s U and V as they were).
        /// They go back to the pool with `source` (`pooledSource`); empty for a 4:2:0 picture.
        public var sourceChroma: [any MTLBuffer] = []
        /// A 10-bit picture's (`beginPartition16`): Y, U and V padded to whole 64×64s in `UInt16`
        /// (strides `sourceStrides16` in samples), from which `k_proxy8` produced the 8-bit `source`
        /// analysis proxy; empty for 8-bit pictures.
        public var source16: [any MTLBuffer] = []
        public var sourceStrides16: [Int] = []
        /// True when the primary source (`source` for 8-bit, `source16` for 10-bit) came from an
        /// external pool (`sourceOwner`) rather than `AV1MetalEncoder.sourcePool`.
        public var externalSource = false
        /// Strong reference keeping externally pooled `MTLBuffer`s alive until every GPU/CPU reader drops this `Partition`.
        public var sourceOwner: (any AnyObject & Sendable)?
        /// Every buffer belonging to `AV1MetalEncoder.sourcePool`, for `keepSource` (empty for 8-bit external sources).
        public var pooledSource: [any MTLBuffer] = []
        /// The analysis's GPU time (`PendingPartition.wait`'s; 0 without GPU work).
        public var gpuSeconds = 0.0
    }

    /// An encoded picture: the decisions, ready for av1core's writer, and the
    /// GPU's reconstruction (cropped planes: Y width × height, U and V half
    /// that, rounded up), which the decoder must reproduce.
    public struct Encoded {
        public var params: av1g_frame_params
        public var blocks: [av1g_block]
        public var blockTxb: [UInt32]
        public var txb: [av1g_txb]
        public var coeffs: [Int16]
        public var reconstruction: [[UInt8]]
        /// The same reconstruction at the post-filters' size, which reaches past
        /// the picture: MiCols·4 × MiRows·4, chroma half that each way.
        public var filterInput: [[UInt8]]

        /// The record, pointing into this value's arrays for the duration of `body`.
        public mutating func withRecord<R>(_ body: (inout av1g_decision_record) throws -> R) rethrows -> R {
            var record = av1g_decision_record()
            record.fp = params
            record.n_blocks = UInt32(blocks.count)
            record.n_txb = UInt32(txb.count)
            record.n_coeffs = UInt64(coeffs.count)
            return try blocks.withUnsafeMutableBufferPointer { b in
                try blockTxb.withUnsafeMutableBufferPointer { bt in
                    try txb.withUnsafeMutableBufferPointer { t in
                        try coeffs.withUnsafeMutableBufferPointer { c in
                            record.blocks = b.baseAddress
                            record.block_txb = bt.baseAddress
                            record.txb = t.baseAddress
                            record.coeffs = c.baseAddress
                            return try body(&record)
                        }
                    }
                }
            }
        }
    }

    let device: any MTLDevice
    let queue: any MTLCommandQueue
    /// The analysis's kernels.
    struct AnalysisKernels {
        /// Per AV1 block size: the analysis kernel and its warps per threadgroup.
        let simd: [Int: (pipeline: any MTLComputePipelineState, warps: Int, threads: Int)]
        /// The thread-per-block analysis kernels of the shapes up to `smallMaxPixels`.
        let small: [Int: any MTLComputePipelineState]
    }
    /// The analysis kernels, general ([0]) and compiled for the hybrid encoder's settings ([1]:
    /// k_analysis.h's `ga_fixed`, which `Run.analysisIsFixed` checks; the same results, without
    /// the general code), each set made on first use: an encoder uses one, and a set takes
    /// seconds to compile.
    private var analysisSets: [AnalysisKernels?] = [nil, nil]
    /// The analysis's 16x16, 32x32 and 64x64 forward DCTs run on the SIMD-group matrix units (k_analysis.h's
    /// `ga_mma`) only where `forwardMMAIsExact` found them bit-identical on this GPU to the passes
    /// they replace: the byte identity rests on an accumulation order Metal doesn't promise.
    /// Otherwise, and on GPUs without them, the old passes.
    public let analysisUsesMatrixUnits: Bool
    /// The forward DCT matrices the matrix units read (k_fwd_matrices: 16, 32 and 64 points, as
    /// the shaders' tables hold them), in device memory rather than a threadgroup copy a block.
    let forwardMatrices: any MTLBuffer

    /// The leaves' chroma proxy's rate terms (k_leaf.h `k_leaf_rates`: 256 qindices × `LEAF_RATE_N`),
    /// worked out on the GPU by the expression k_leaf would otherwise evaluate a coefficient at a time.
    let leafRates: any MTLBuffer

    /// Copies the shaders' forward DCT matrices into a buffer (dev_tx.h `GA_FWD_MATRIX_FLOATS`).
    static func makeForwardMatrices(device: any MTLDevice, library: any MTLLibrary) throws -> any MTLBuffer {
        // (dev_tx.h's GA_FWD_TABLE_FLOATS: the matrices, then 19 x 3 scans' inverses of 1024 uint16)
        try makeTable("k_fwd_matrices", floats: 256 + 1024 + 4096 + 19 * 3 * 512, device: device, library: library)
    }

    /// A table a kernel fills, a thread a float (`function`'s buffer 0), once an encoder.
    static func makeTable(_ name: String, floats: Int, device: any MTLDevice, library: any MTLLibrary) throws -> any MTLBuffer {
        guard let function = library.makeFunction(name: name) else { throw Failure.metal("no \(name)") }
        let pipeline = try Self.pipeline(function, threads: 256, device: device)
        guard let buffer = device.makeBuffer(length: floats * 4, options: .storageModeShared),
              let queue = device.makeCommandQueue(), let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder()
        else { throw Failure.metal("no buffers for \(name)") }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(buffer, offset: 0, index: 0)
        enc.dispatchThreadgroups(MTLSize(width: (floats + 255) / 256, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { throw Failure.metal("\(name) failed") }
        return buffer
    }

    /// The check's answers by device (`registryID`): once a device, not a picture or an encoder.
    private final class MMAVerdicts: @unchecked Sendable {
        let lock = NSLock()
        var byDevice: [UInt64: Bool] = [:]
    }
    private static let mmaVerdicts = MMAVerdicts()

    /// Whether k_fwd_mma_check's two forward DCTs agree bit for bit on every output at each size
    /// the analysis puts on the matrix units (`for (w, threads)` below), over a fixed set of residuals:
    /// random in ±255, sparse ±255, small values, constant blocks, ramps. The reference is the
    /// passes k_analysis otherwise runs at that size; their row pass takes the column pass's
    /// non-integer outputs, so both passes' float order is tested. `forceMismatch` flips one
    /// output's low bit before the comparison (the fallback's test); its answer isn't cached.
    public static func forwardMMAIsExact(device: any MTLDevice, library: any MTLLibrary, forceMismatch: Bool = false) throws -> Bool {
        if forceMismatch { return try runForwardMMACheck(device: device, library: library, forceMismatch: true) }
        mmaVerdicts.lock.lock()
        defer { mmaVerdicts.lock.unlock() }
        if let v = mmaVerdicts.byDevice[device.registryID] { return v }
        let v = try runForwardMMACheck(device: device, library: library, forceMismatch: false)
        mmaVerdicts.byDevice[device.registryID] = v
        return v
    }

    private static func runForwardMMACheck(device: any MTLDevice, library: any MTLLibrary, forceMismatch: Bool) throws -> Bool {
        let matrices = try makeForwardMatrices(device: device, library: library)
        guard let queue = device.makeCommandQueue() else { throw Failure.metal("no queue for k_fwd_mma_check") }
        // (size, threads a block: as k_analysis runs it, 64x64's RD on the first 128 of its 256; and
        // as k_inter runs it, 16x16 and 32x32 the same, 64x64 on 128)
        for (w, threads, name) in [(16, 32, "16"), (32, 128, "32"), (64, 256, "64"), (64, 128, "64t128")] {
            guard let function = library.makeFunction(name: "k_fwd_mma_check_\(name)") else { throw Failure.metal("no k_fwd_mma_check_\(name)") }
            let pipeline = try Self.pipeline(function, threads: threads, device: device)
            let blocks = 96, area = w * w, n = blocks * area, outputs = blocks * min(w, 32) * min(w, 32)
            var res = [Int16](repeating: 0, count: n)
            var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
            func next() -> Int {
                seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return Int(truncatingIfNeeded: seed >> 33)
            }
            for b in 0..<blocks {
                for p in 0..<area {
                    let i = p / w, j = p % w, r = next()
                    let v: Int
                    switch b % 6 {
                    case 0, 1: v = r % 511 - 255                                // anything
                    case 2: v = r % 4 == 0 ? (r & 8 == 0 ? 255 : -255) : 0      // sparse extremes
                    case 3: v = r % 7 - 3                                       // small
                    case 4: v = (b * 37) % 511 - 255                            // constant
                    default: v = (i * 13 + j * 7 + b) % 511 - 255               // ramps
                    }
                    res[b * area + p] = Int16(v)
                }
            }
            guard let resBuf = device.makeBuffer(bytes: res, length: n * 2, options: .storageModeShared),
                  let mma = device.makeBuffer(length: outputs * 4, options: .storageModeShared),
                  let ref = device.makeBuffer(length: outputs * 4, options: .storageModeShared),
                  let have = device.makeBuffer(length: 4, options: .storageModeShared),
                  let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder()
            else { throw Failure.metal("no buffers for k_fwd_mma_check") }
            have.contents().storeBytes(of: UInt32(0), as: UInt32.self)
            enc.setComputePipelineState(pipeline)
            enc.setBuffer(resBuf, offset: 0, index: 0)
            enc.setBuffer(mma, offset: 0, index: 1)
            enc.setBuffer(ref, offset: 0, index: 2)
            enc.setBuffer(have, offset: 0, index: 3)
            enc.setBuffer(matrices, offset: 0, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: blocks, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else { throw Failure.metal("k_fwd_mma_check failed") }
            guard have.contents().load(as: UInt32.self) == 1 else { return false }  // (no matrix units)
            let a = mma.contents().bindMemory(to: UInt32.self, capacity: outputs)
            let b = ref.contents().bindMemory(to: UInt32.self, capacity: outputs)
            if forceMismatch { a[outputs / 2] ^= 1 }
            for p in 0..<outputs where a[p] != b[p] { return false }
        }
        return true
    }
    private let analysisLock = NSLock()
    private let library: any MTLLibrary
    static let smallThreads = 128
    /// The largest shape (in pixels) the thread-per-block kernel takes: av1gpu's 64, and 8x16 / 16x8.
    static let smallMaxPixels = 128
    let dp: any MTLComputePipelineState
    let leaf: any MTLComputePipelineState, leafScan: any MTLComputePipelineState
    let leafSmall: any MTLComputePipelineState
    /// k_leaf_out: the partition as `Run.leafBlocks` reads it, into the picture's `Readout`.
    let leafOut: any MTLComputePipelineState
    /// Inter frames' motion search: k_me, and per block size of 8×8 and up k_inter and its warps.
    let motionSearch: any MTLComputePipelineState, projectionSearch: any MTLComputePipelineState
    /// k_proj_sums: the previous picture's 64-sample strips, every SB's, which k_proj then reads
    let projectionSums: any MTLComputePipelineState
    /// k_proj_sums's table (128 sums an SB of the picture), kept across pictures: the kernel writes
    /// every entry k_proj reads.
    private var projectionTable: (any MTLBuffer)?
    /// k_proj_sums runs where at least 1 / projectionTableShare of the SBs search: below that,
    /// summing the strips a search reads (~20 SBs' worth) costs less than summing the picture's.
    static let projectionTableShare = 8
    func projectionTable(superblocks n: Int) throws -> any MTLBuffer {
        if let t = projectionTable, t.length >= n * 512 { return t }
        guard let t = device.makeBuffer(length: n * 512, options: .storageModePrivate) else { throw Failure.metal("no projection table for \(n) SBs") }
        projectionTable = t
        return t
    }
    /// k_inter_sad: an SB's distinct inter candidates and its 8x8s' SAD at each, which k_inter sums.
    let candidateSAD: any MTLComputePipelineState
    /// k_chroma420: a 4:4:4 picture's analysis chroma, from its full-size planes (`beginPartition(chroma444:)`).
    let chroma420: any MTLComputePipelineState
    /// k_proxy8: a 10-bit picture's 8-bit analysis proxy (`u16 >> 2 -> u8`, `beginPartition16`).
    let proxy8: any MTLComputePipelineState
    /// k_inter_sad's tables (GpMeU and the SADs, per SB of the picture), kept across pictures: the
    /// kernel writes every entry k_inter reads, so they're neither cleared nor reallocated.
    private var interTables: (candidates: any MTLBuffer, sad: any MTLBuffer)?
    func interTables(superblocks n: Int) throws -> (candidates: any MTLBuffer, sad: any MTLBuffer) {
        let bytes = n * MemoryLayout<GpMeU>.stride, sadBytes = n * (1 + 16 * Int(GP_ME_KEEP)) * 64 * 2  // GP_ME_U per SB
        if let t = interTables, t.candidates.length >= bytes, t.sad.length >= sadBytes { return t }
        guard let c = device.makeBuffer(length: bytes, options: .storageModeShared),
              let s = device.makeBuffer(length: sadBytes, options: .storageModeShared)
        else { throw Failure.metal("no inter tables for \(n) SBs") }
        interTables = (c, s)
        return (c, s)
    }
    let inter: [Int: (pipeline: any MTLComputePipelineState, blocks: Int, threads: Int)]
    /// Keep each superblock's analysis, partition and leaf decisions from the
    /// previous picture when the source they read hasn't changed (the
    /// superblock itself and the left, above, above-left, above-right and
    /// below-left ones, whose edge pixels it predicts from). Screen content
    /// mostly stands still, so a sequence analyzes only what moved. The
    /// results are the same as analyzing everything.
    public var reusesAnalysis = false
    /// Skip the analysis of 32×32 and larger shapes where the source's
    /// variance is above this many quantizer steps squared, as they rarely win
    /// there (0: analyze them everywhere). On the reference traces 4 costs at
    /// most 0.4 % of bytes (5K), and 1 at most 1.1 %, for ~10–20 % of the
    /// analysis (BENCHMARKS.md).
    public var busyBlockPrune: Float = 0
    /// Try each directional mode's angle deltas (the preset's choice). Off
    /// trades ~0.1–0.9 % of bytes for ~20–30 % of the analysis.
    public var searchesAngleDeltas = true
    /// With `searchesAngleDeltas`: search them only in an inter frame that
    /// codes (doesn't copy) at most this share of its superblocks; key frames
    /// and still pictures count as all coded. A picture that changes all over
    /// (a key frame, a full-screen change) then codes ~30 % faster at 5K for
    /// 0.3–1.7 % more of its bytes, and one that changes in places keeps them:
    /// whole streams +0.3 % at most (BENCHMARKS.md). 1: always. Superblocks kept
    /// from earlier pictures keep the analysis they had, either way.
    public var angleDeltasUpToShare = 0.5
    /// Superblocks kept from the previous picture in the last one.
    public private(set) var lastKeptSuperblocks = 0
    var cache: AnalysisCache?
    /// Padded source planes of partitions already waited on, for the next picture of the same
    /// geometry: making and clearing 22 MB of shared memory per 5K picture cost milliseconds.
    var sourcePool: [[any MTLBuffer]] = []
    /// Guards the source pool and `readEvent`: a picture's analysis is set up on one thread while
    /// the last one's is read on another.
    private let poolLock = NSLock()

    func takeSource(_ lengths: [Int], gpuWrites: Set<Int> = []) throws -> [any MTLBuffer] {
        poolLock.lock()
        defer { poolLock.unlock() }
        var made: [any MTLBuffer] = []
        // LIFO: prefer the most recently returned source set so `sourcePlan` sees the smallest diff
        // and reaches across key frames instead of pulling an older, unreachable pre-keyframe set.
        if let i = sourcePool.lastIndex(where: { buf in
            buf.count == lengths.count && buf.indices.allSatisfy {
                buf[$0].length == max(16, lengths[$0])
                    && (buf[$0].hazardTrackingMode == .untracked) == !gpuWrites.contains($0)
            }
        }) {
            return sourcePool.remove(at: i)
        }
        // (new buffers hold no picture, whatever a set that had their identity held)
        defer { if let first = made.first { sourceHolds[ObjectIdentifier(first)] = nil } }
        // Untracked: the CPU writes a source before the analysis that reads it is committed, and
        // every GPU use only reads it (the next picture's motion search, the hybrid's filters),
        // so Metal needn't order those command buffers behind one another. Those the GPU writes
        // (`gpuWrites`: a 4:4:4 picture's analysis chroma, k_chroma420's, which an analysis split
        // in two writes in its first command buffer and reads in its second) are tracked.
        made = try lengths.enumerated().map { i, length in
            let options: MTLResourceOptions = gpuWrites.contains(i) ? .storageModeShared : [.storageModeShared, .hazardTrackingModeUntracked]
            guard let b = device.makeBuffer(length: max(16, length), options: options)
            else { throw Failure.metal("no buffer of \(length) bytes") }
            return b
        }
        return made
    }

    /// A picture's source as the caller identifies it, for the padded copy (`beginPartition`'s
    /// `source`): `id`, unique to its samples, and what changed since picture `from`'s (per 64×64,
    /// raster, nonzero where it may differ; nil: not known). A pooled set that holds a picture the
    /// changes reach back to is brought up to date by copying only the 64×64s that changed since.
    public struct SourceChange: Sendable {
        public var id: UInt64
        public var from: UInt64
        public var changed: [UInt8]?
        public init(id: UInt64, from: UInt64, changed: [UInt8]?) {
            (self.id, self.from, self.changed) = (id, from, changed)
        }
    }
    /// The picture (`SourceChange.id`) each pooled source set holds, by its first buffer, set once
    /// a source is copied into it (the CPU's planes; the GPU's, a 4:4:4 picture's analysis chroma,
    /// are made from them anew). Guarded by `poolLock`.
    private var sourceHolds: [ObjectIdentifier: UInt64] = [:]
    /// The last pictures' `SourceChange`s with their maps, newest last (at most `sourceChangesKept`).
    private var sourceChanges: [SourceChange] = []
    static let sourceChangesKept = 6
    /// A picture's padded source goes into a pooled set by copying only the 64×64s that changed
    /// since the picture the set holds, when its `SourceChange`s reach back to it (on); off,
    /// every picture's is copied whole. The same buffers either way.
    public var updatesSourcesInPlace = true
    /// Sources copied whole, and in place (`updatesSourcesInPlace`), so far.
    public private(set) var sourcesCopiedWhole = 0, sourcesCopiedInPlace = 0

    /// Records `source` and returns what to copy into `set` for it: nil, all of it; else per
    /// 64×64 (`count`), nonzero where the set's picture differs from `source`'s (the changes from
    /// the set's picture to it, OR-ed).
    func sourcePlan(_ set: [any MTLBuffer], _ source: SourceChange?, count: Int) -> [UInt8]? {
        poolLock.lock()
        defer { poolLock.unlock() }
        guard let first = set.first else { return nil }
        // (it holds no known picture until its copy is done: `noteSource`)
        let holds = sourceHolds.removeValue(forKey: ObjectIdentifier(first))
        guard let source else {
            sourcesCopiedWhole += 1
            return nil
        }
        if source.from != 0, let c = source.changed, c.count == count {
            sourceChanges.removeAll { $0.id == source.id }
            sourceChanges.append(source)
            if sourceChanges.count > Self.sourceChangesKept { sourceChanges.removeFirst() }
        }
        sourcesCopiedWhole += 1
        guard updatesSourcesInPlace, let held = holds else { return nil }
        var union = [UInt8](repeating: 0, count: count)
        var at = source.id
        for _ in 0...Self.sourceChangesKept {
            if at == held {
                (sourcesCopiedWhole, sourcesCopiedInPlace) = (sourcesCopiedWhole - 1, sourcesCopiedInPlace + 1)
                return union
            }
            guard let step = sourceChanges.last(where: { $0.id == at }), let c = step.changed, c.count == count else { return nil }
            for i in 0..<count where c[i] != 0 { union[i] = 1 }
            at = step.from
        }
        return nil
    }

    /// `set` now holds picture `id` (nil: none known).
    func noteSource(_ set: [any MTLBuffer], holds id: UInt64?) {
        poolLock.lock()
        defer { poolLock.unlock() }
        guard let first = set.first else { return }
        sourceHolds[ObjectIdentifier(first)] = id
        if sourceHolds.count > 16 {
            // (entries of sets long gone: a new set made under one of their identities clears it)
            sourceHolds = sourceHolds.filter { $0.key == ObjectIdentifier(first) }
        }
    }

    /// Learned pruning's buffers (`Run.kept`), from picture to picture: the ML kernels write every
    /// entry they read, so they're neither made nor cleared again (29 MB a 5K picture, ~2 ms).
    private var mlScratch: [Int: any MTLBuffer] = [:]
    func mlBuffer(_ slot: Int, length: Int) throws -> any MTLBuffer {
        poolLock.lock()
        defer { poolLock.unlock() }
        if let b = mlScratch[slot], b.length >= length { return b }
        guard let b = device.makeBuffer(length: max(16, length), options: .storageModeShared)
        else { throw Failure.metal("no buffer of \(length) bytes") }
        mlScratch[slot] = b
        return b
    }

    /// A picture's partition as the CPU reads it (k_leaf_out), apart from the analysis's buffers,
    /// which the next picture's analysis overwrites: per SB the leaf count, per leaf
    /// (sb * GP_MAX_LEAVES + k) the block, luma tx type and motion. Two, alternating by `seq`, so
    /// that picture k + 1's analysis runs while picture k's is read on the CPU; picture k + 2's
    /// waits for that read (`readEvent`).
    struct Readout {
        let blocks: any MTLBuffer, types: any MTLBuffer, inter: any MTLBuffer, counts: any MTLBuffer
    }
    private var readouts: [Readout?] = [nil, nil]
    func readout(_ parity: Int, superblocks nSb: Int) throws -> Readout {
        poolLock.lock()
        defer { poolLock.unlock() }
        let leaves = nSb * Int(GP_MAX_LEAVES)
        if let r = readouts[parity], r.counts.length >= nSb * 2, r.blocks.length >= leaves * MemoryLayout<av1g_block>.stride {
            return r
        }
        func make(_ length: Int) throws -> any MTLBuffer {
            guard let b = device.makeBuffer(length: max(16, length), options: .storageModeShared)
            else { throw Failure.metal("no buffer of \(length) bytes") }
            return b
        }
        let r = Readout(blocks: try make(leaves * MemoryLayout<av1g_block>.stride), types: try make(leaves),
                        inter: try make(leaves * MemoryLayout<av1g_block_inter>.stride), counts: try make(nSb * 2))
        readouts[parity] = r
        return r
    }
    /// An inter frame's analysis ordered behind `gate` (`beginPartition(after:)`) runs its motion
    /// search and inter candidates (4-5 ms of a mostly-new 5K picture's) ahead of it, in a command
    /// buffer of their own: in the time the GPU would otherwise wait for the filters in front,
    /// which wait for their closed loop on the CPU. Only the rest waits for the gate. (On: the
    /// 5K all-new stream's period 21.1 -> 18.6 ms.)
    public var splitsMotion = true
    /// Seeding an inter frame's motion search with the picture before's (GpImage.meSeedIn): where a
    /// 16×16's search ran in the picture before, its no-motion window is ±`zeroRadius` instead of
    /// ±8, and a ±`seedRadius` window around that picture's whole-sample best joins the search.
    public struct MotionSeed: Sendable, Equatable {
        /// No motion's window where there is a seed: 8, 4 or 2.
        public var zeroRadius = 4
        /// The seed's window: 4 or 2.
        public var seedRadius = 2
        /// A best of no motion seeds too (its window then ±`zeroRadius`).
        public var zeroSeeds = false
        /// The seed's centre is one of the inter gate's.
        public var inGate = false
        /// Only in a mostly-new picture after a mostly-new picture (a run's: video), not screens'.
        public var runsOnly = false
        public init() {}
    }
    /// nil: off.
    public var motionSeed: MotionSeed?
    /// The last analysis's seeds (k_me's per 16×16) and whether it was mostly new; nil: none (no
    /// motion search). The next one reads them on the GPU, after this one writes them (the
    /// queue's order: the buffer is tracked).
    var lastMotionSeed: (buffer: any MTLBuffer, newPicture: Bool)?
    /// k_me as k_me_seed (function constant 2), compiled the first time a picture seeds (or by
    /// `AV1HybridEncoder.compileKernels`, on another thread: `analysisLock`).
    private var seededMotionSearch: (any MTLComputePipelineState)?
    func motionSearch(seeded: Bool) throws -> any MTLComputePipelineState {
        guard seeded else { return motionSearch }
        analysisLock.lock()
        defer { analysisLock.unlock() }
        if let p = seededMotionSearch { return p }
        let values = MTLFunctionConstantValues()
        var on = true
        values.setConstantValue(&on, type: .bool, index: 2)
        let p = try Self.pipeline(try library.makeFunction(name: "k_me", constantValues: values), threads: 128, device: device)
        seededMotionSearch = p
        return p
    }
    /// The last analysis set up reads the analysis's own buffers on the CPU (it has no GPU work,
    /// and so no `Readout`): the next one's GPU work waits for that read.
    var lastReadsLive = false

    /// The padded source of the last partition waited on. The one before goes back to the pool:
    /// the analyses that read it (its own, and the next picture's motion search) are done.
    var lastSource: [any MTLBuffer]?
    func keepSource(_ planes: [any MTLBuffer]) {
        poolLock.lock()
        defer { poolLock.unlock() }
        if let old = lastSource, !old.isEmpty {
            // (sets of another geometry or chroma format, from before a change, give way: they'd
            // otherwise hold the pool's places and every later picture make its own)
            var i = 0
            while i < sourcePool.count {
                if Self.sameLengths(sourcePool[i], old) { i += 1 } else { sourcePool.remove(at: i) }
            }
            // Keep the newest two sets: dropping `old` when full would keep stale (or pre-keyframe)
            // sets in the pool and force whole copies instead of in-place updates.
            if sourcePool.count >= 2 { sourcePool.removeFirst() }
            sourcePool.append(old)
        }
        lastSource = planes.isEmpty ? nil : planes
    }

    /// Whether two source sets have the same buffers' lengths and hazard tracking (without allocating: on every picture).
    static func sameLengths(_ a: [any MTLBuffer], _ b: [any MTLBuffer]) -> Bool {
        guard a.count == b.count else { return false }
        for k in a.indices {
            if a[k].length != b[k].length || (a[k].hazardTrackingMode == .untracked) != (b[k].hazardTrackingMode == .untracked) {
                return false
            }
        }
        return true
    }

    /// The padded source of the last analysis set up: the next inter frame's motion search
    /// predicts from it.
    var referenceSource: [any MTLBuffer]?
    /// Keeps an externally pooled `referenceSource` alive while the next inter frame may still read it.
    var referenceSourceOwner: (any AnyObject & Sendable)?

    /// The next inter frame's motion search predicts from this luma plane instead (padded as a
    /// source is): a decoded picture, for a frame that codes the same source again
    /// (`AV1HybridEncoder.encodeTwoSteps`). Only luma is read from a reference.
    func setReference(y: UnsafePointer<UInt8>, width: Int, height: Int) throws {
        let aw = ((2 * ((width + 7) >> 3) + 15) >> 4) * 64, ah = ((2 * ((height + 7) >> 3) + 15) >> 4) * 64
        let planes = try takeSource([aw * ah, aw / 2 * (ah / 2), aw / 2 * (ah / 2)])
        noteSource(planes, holds: nil)  // (a decoded picture's luma, no source's)
        let d = planes[0].contents().assumingMemoryBound(to: UInt8.self)
        for row in 0..<ah {
            let line = d + row * aw, from = y + min(row, height - 1) * width
            line.update(from: from, count: width)
            (line + width).update(repeating: from[width - 1], count: aw - width)
        }
        referenceSource = planes
        referenceSourceOwner = nil
        lastMotionSeed = nil
    }

    /// Orders pictures' analyses on the GPU behind the CPU's reading of earlier ones, whose buffers
    /// they overwrite: a picture's analysis is committed while the last one still runs, and its
    /// command buffer waits until the event reaches `Run.waitsForRead`, the `seq` of the picture
    /// two before (whose `Readout` it reuses), or of the one before when that one's partition is
    /// read from the analysis's own buffers (it had no GPU work). The CPU reads a partition from
    /// its readout, which the next analysis leaves alone: that one starts as soon as the GPU is
    /// done with the last, not once the CPU has read it.
    let readEvent: any MTLSharedEvent
    /// What a caller orders analyses behind on the GPU besides the reading of the one before
    /// (`beginPartition(after:)`): it raises the value with `openGate` as the work they're
    /// ordered behind ends. `AV1HybridEncoder` orders a picture's analysis behind the filters of
    /// the picture two before, so that those, which the next closed loop waits for, have the GPU
    /// as soon as their closed loop ends rather than queueing behind an analysis.
    let gate: any MTLSharedEvent
    /// Raises `gate` to `value` (never lowers it).
    public func openGate(_ value: UInt64) {
        poolLock.lock()
        defer { poolLock.unlock() }
        if gate.signaledValue < value {
            gate.signaledValue = value
            AV1HybridEncoder.trace("gate \(value)")
        }
    }
    /// Analyses set up so far (each Run's `seq`).
    var runCount: UInt64 = 0
    /// Run `seq`'s results are read (or never will be).
    func markRead(_ seq: UInt64) {
        poolLock.lock()
        defer { poolLock.unlock() }
        if readEvent.signaledValue < seq {
            readEvent.signaledValue = seq
            AV1HybridEncoder.trace("readEvent \(seq)")
        }
    }

    /// Analyze every superblock of the next picture (keeping nothing from the ones before), as a
    /// stream's first picture must when the cache holds an earlier stream's inter frames.
    public func forgetAnalysis() {
        cache?.previous = nil
    }

    /// The buffers a picture's analysis leaves behind, and the source it read.
    final class AnalysisCache {
        let key: [UInt8]
        let blockResults: any MTLBuffer, leaves: any MTLBuffer, leafCount: any MTLBuffer
        let leafDecisions: any MTLBuffer, sbJ: any MTLBuffer
        /// An inter frame's analysis (GpInterRes, parallel to blockResults).
        let interResults: any MTLBuffer
        /// Per SB, whether its analysis is kept (`keep`), and the SBs to analyze (raster,
        /// staleCount of them: `stale`): two of each, alternating, as the last picture's analysis
        /// may still be reading its own while the next picture's are set.
        private let keeps: [any MTLBuffer], stales: [any MTLBuffer]
        private var flip = 0
        var keep: any MTLBuffer { keeps[flip] }
        var stale: any MTLBuffer { stales[flip] }
        var staleCount = 0
        var previous: [[UInt8]]? = nil
        /// Per SB, whether an analysis of it is kept: false for one the cache's first picture
        /// skipped (`markUnchanged`), until a picture analyzes it.
        var analyzed: [Bool] = []
        /// The last picture was the cache's first, an inter frame's (with `skip`), which analyzed
        /// only the SBs it codes: its analysis chooses its kernels as for every SB, as it did when
        /// it analyzed them all (`Run.choiceSuperblocks`).
        var firstWithSkip = false
        /// The last picture's qindex per 64x64 (delta-q), or nil.
        var previousQ: [UInt8]? = nil
        var keptCount = 0
        /// Each SB's blocks, luma tx types and motion as the last partition that analyzed it read
        /// them, for SBs kept since: `count` of them from `start` in a partition's arrays
        /// (`generations[generation]`, which they keep; count 0: none).
        struct Entry {
            var generation: Int32 = -1, start: Int32 = 0, count: Int32 = 0
        }
        var entries: [Entry] = []
        /// Partitions' arrays that entries point into (motion empty: not an inter frame's), and
        /// the entries that do; a slot nothing points into is free (`users` 0, arrays empty).
        var generations: [(blocks: [av1g_block], types: [UInt8], inter: [av1g_block_inter])] = []
        var users: [Int] = []
        /// The blocks and SBs its buffers hold (at least the picture's: a recycled cache's).
        let blockCapacity: Int, sbCapacity: Int
        /// The ranges of its buffers the first analysis that uses it clears on the GPU before
        /// anything else (`takeClears`), when it took an earlier cache's buffers; empty otherwise.
        private var clears: [(buffer: any MTLBuffer, length: Int)] = []

        /// A cache for pictures of `key`. With `old` (the cache it replaces), when its buffers are
        /// large enough, it takes them, and they read as new ones do: zero, where the analysis uses
        /// them. They are cleared on the GPU, behind the analyses still using them, not on the CPU
        /// as the picture is set up (a 5K picture's are ≈ 100 MB: its set-up was 4.3 ms, not 1).
        init(key: [UInt8], device: any MTLDevice, blocks: Int, superblocks nSb: Int, recycling old: AnalysisCache? = nil) throws {
            self.key = key
            let lengths = [blocks * MemoryLayout<GpBlockRes>.stride, blocks * MemoryLayout<GpInterRes>.stride,
                           nSb * Int(GP_MAX_LEAVES) * MemoryLayout<GpLeaf>.stride, nSb * 2,
                           nSb * Int(GP_MAX_LEAVES) * MemoryLayout<GpLeafDecision>.stride, nSb * 4]
            if let old, old.blockCapacity >= blocks, old.sbCapacity >= nSb {
                (blockResults, interResults, leaves, leafCount, leafDecisions, sbJ) =
                    (old.blockResults, old.interResults, old.leaves, old.leafCount, old.leafDecisions, old.sbJ)
                (keeps, stales) = (old.keeps, old.stales)
                // (the old cache's last picture may still read its own keep and stale lists:
                // the next picture takes the other pair, as it would have)
                flip = old.flip
                (blockCapacity, sbCapacity) = (old.blockCapacity, old.sbCapacity)
                clears = zip([blockResults, interResults, leaves, leafCount, leafDecisions, sbJ], lengths).map { ($0, $1) }
                return
            }
            func make(_ n: Int) throws -> any MTLBuffer {
                guard let b = device.makeBuffer(length: max(16, n), options: .storageModeShared)
                else { throw Failure.metal("no buffer of \(n) bytes") }
                memset(b.contents(), 0, b.length)
                return b
            }
            blockResults = try make(lengths[0])
            interResults = try make(lengths[1])
            leaves = try make(lengths[2])
            leafCount = try make(lengths[3])
            leafDecisions = try make(lengths[4])
            sbJ = try make(lengths[5])
            keeps = [try make(nSb), try make(nSb)]
            stales = [try make(nSb * 4), try make(nSb * 4)]
            (blockCapacity, sbCapacity) = (blocks, nSb)
        }

        /// The clears its first analysis does before anything else (once).
        func takeClears() -> [(buffer: any MTLBuffer, length: Int)] {
            defer { clears = [] }
            return clears
        }

        /// Sets `keep` from the new source against the previous one, and remembers the new one.
        /// `skip` (per SB, raster): SBs the caller won't use the analysis of (an inter frame's
        /// copies), kept without analysis; one whose source changed keeps the source its analysis
        /// is of, so that a later picture analyzes it. `sampleBytes`: 1 (8-bit) or 2 (10-bit).
        func markUnchanged(y: UnsafeRawPointer, u: UnsafeRawPointer, v: UnsafeRawPointer,
                           width: Int, height: Int, chroma444: Bool = false, sampleBytes: Int = 1,
                           sbCols: Int, sbRows: Int, skip: [UInt8]? = nil,
                           sbQindex: [UInt8]? = nil) {
            // a 64x64 whose qindex changed is analyzed again, as one whose source did
            let qmap = sbQindex?.count == sbCols * sbRows ? sbQindex : nil
            defer { previousQ = qmap }
            let qChanged: (Int) -> Bool = { [previousQ] i in (qmap?[i] ?? 0) != (previousQ?[i] ?? 0) }
            flip ^= 1
            // (a 4:4:4 picture's chroma is full size: an SB whose chroma changed is analyzed again, as
            // its 2×2 means, which the analysis reads, may have)
            let (cw, ch) = chroma444 ? (width, height) : ((width + 1) / 2, (height + 1) / 2)
            let planes = [(y.assumingMemoryBound(to: UInt8.self), width, height),
                          (u.assumingMemoryBound(to: UInt8.self), cw, ch),
                          (v.assumingMemoryBound(to: UInt8.self), cw, ch)]
            let k = keep.contents().assumingMemoryBound(to: UInt8.self)
            let list = stale.contents().assumingMemoryBound(to: UInt32.self)
            let nSb = sbCols * sbRows
            guard let prev = previous else {
                staleCount = 0
                analyzed = [Bool](repeating: true, count: nSb)
                for i in 0..<nSb {
                    let isStale = skip.map { $0[i] == 0 } ?? true
                    k[i] = isStale ? 0 : 1
                    analyzed[i] = isStale
                    if isStale {
                        list[staleCount] = UInt32(i)
                        staleCount += 1
                    }
                }
                keptCount = nSb - staleCount
                firstWithSkip = skip != nil
                previous = planes.map { Array(UnsafeBufferPointer(start: $0.0, count: $0.1 * $0.2 * sampleBytes)) }
                return
            }
            firstWithSkip = false
            var changed = [Bool](repeating: false, count: nSb)
            if let skip {
                for i in changed.indices { changed[i] = skip[i] == 0 }
            } else {
                for i in changed.indices where !analyzed[i] { changed[i] = true }
            }
            for (p, (pixels, w, h)) in planes.enumerated() where skip == nil {
                let side = p == 0 || chroma444 ? 64 : 32
                let wBytes = w * sampleBytes
                prev[p].withUnsafeBufferPointer { old in
                    for sr in 0..<sbRows {
                        for sc in 0..<sbCols where !changed[sr * sbCols + sc] {
                            let x0 = sc * side, y0 = sr * side
                            guard x0 < w, y0 < h else { continue }
                            let x0Bytes = x0 * sampleBytes, nBytes = min(side, w - x0) * sampleBytes
                            for row in y0..<min(y0 + side, h) where memcmp(pixels + row * wBytes + x0Bytes, old.baseAddress! + row * wBytes + x0Bytes, nBytes) != 0 {
                                changed[sr * sbCols + sc] = true
                                break
                            }
                        }
                    }
                }
            }
            for i in changed.indices where qChanged(i) { changed[i] = true }
            func changedAt(_ r: Int, _ c: Int) -> Bool { r >= 0 && c >= 0 && r < sbRows && c < sbCols && changed[r * sbCols + c] }
            keptCount = 0
            staleCount = 0
            for r in 0..<sbRows {
                for c in 0..<sbCols {
                    let isStale = skip.map { $0[r * sbCols + c] == 0 }
                        ?? (changedAt(r, c) || changedAt(r, c - 1) || changedAt(r - 1, c) || changedAt(r - 1, c - 1)
                            || changedAt(r - 1, c + 1) || changedAt(r + 1, c - 1))
                    k[r * sbCols + c] = isStale ? 0 : 1
                    if isStale {
                        analyzed[r * sbCols + c] = true
                        list[staleCount] = UInt32(r * sbCols + c)
                        staleCount += 1
                    } else {
                        keptCount += 1
                    }
                }
            }
            let copies = changed.indices.map { i in changed[i] && (skip.map { $0[i] == 0 } ?? true) }
            for (p, (pixels, w, h)) in planes.enumerated() {
                let side = p == 0 || chroma444 ? 64 : 32
                let wBytes = w * sampleBytes
                previous![p].withUnsafeMutableBufferPointer { old in
                    let planes = AV1MetalEncoder.Lines(to: old.baseAddress!, from: pixels)
                    DispatchQueue.concurrentPerform(iterations: sbRows) { sr in
                        let (base, pixels) = (planes.to, planes.from)
                        let y0 = sr * side
                        guard y0 < h else { return }
                        var sc = 0
                        while sc < sbCols {
                            guard copies[sr * sbCols + sc] else { sc += 1; continue }
                            var end = sc + 1
                            while end < sbCols && copies[sr * sbCols + end] { end += 1 }
                            let x0 = sc * side, n = min(end * side, w) - x0
                            if n > 0 {
                                let x0Bytes = x0 * sampleBytes, nBytes = n * sampleBytes
                                for row in y0..<min(y0 + side, h) {
                                    (base + row * wBytes + x0Bytes).update(from: pixels + row * wBytes + x0Bytes, count: nBytes)
                                }
                            }
                            sc = end
                        }
                    }
                }
            }
        }
    }

    /// The cache for a picture of this geometry and these settings (made anew
    /// when they change, so its first picture keeps nothing); nil unless
    /// `reusesAnalysis`. (`chroma444`: the source it compares has full-size chroma; `tenBit`: 10-bit.)
    func analysisCache(width: Int, height: Int, qindex: Int, shapeMask: Int32, blocks: Int, superblocks: Int,
                       newPicture: NewPictureAnalysis? = nil, chroma444: Bool = false, tenBit: Bool = false) throws -> AnalysisCache? {
        guard reusesAnalysis else { cache = nil; return nil }
        var p = params
        var key = withUnsafeBytes(of: &p) { Array($0) }
        for v in [width, height, qindex, tiling.columnsLog2, tiling.rowsLog2, decidesLeaves ? 1 : 0,
                  Int(busyBlockPrune.bitPattern), searchesAngleDeltas ? 1 : 0, leafTxSearchPixels,
                  leafChromaAngledModes ? 1 : 0, Int(shapeMask),
                  Int(newPicture?.eps?.bitPattern ?? 0xFFFF_FFFF), Int(newPicture?.modeEps?.bitPattern ?? 0xFFFF_FFFF),
                  (newPicture?.preset).map { Int(AV1MetalEncoder.params(for: $0).txSearchCL) * 16 + Int(AV1MetalEncoder.params(for: $0).uvK) } ?? -1,
                  (newPicture?.subpel).map { $0 ? 1 : 0 } ?? -1, chroma444 ? 1 : 0, tenBit ? 1 : 0] {
            withUnsafeBytes(of: v) { key += $0 }
        }
        if let cache, cache.key == key { return cache }
        cache = try AnalysisCache(key: key, device: device, blocks: blocks, superblocks: superblocks, recycling: cache)
        return cache
    }

    /// k_leaf's threadgroup: LEAF_NW (1) SIMD-groups, one leaf each at a time.
    static let leafThreads = 32
    /// k_leaf_small's threadgroup: a leaf a thread (k_leaf.h LEAF_SMALL_TG).
    static let leafSmallThreads = 32
    /// After the partition, also decide every leaf's chroma mode and CfL and
    /// its luma tx type on the GPU, from the source (k_leaf): the partition's
    /// blocks then carry them, for a closed loop that only quantizes.
    public var decidesLeaves = false
    /// The largest block (in pixels) whose luma tx type `decidesLeaves`
    /// searches; larger ones take DCT_DCT. Up to 256 (16×16), where an intra set
    /// stops offering more. 256 is the most exact; 128 saves ~13 % of a moving
    /// picture's GPU time for ~0.1–0.2 % of bytes (BENCHMARKS.md).
    public var leafTxSearchPixels = 256
    /// Whether `decidesLeaves` screens the six angled chroma modes too. Off
    /// saves ~5–8 % of a moving picture's GPU time for 0–0.3 % of bytes.
    public var leafChromaAngledModes = true
    /// Inter frames' motion search refines vectors to quarter samples (off: whole
    /// samples). The frame must then allow them (av1g_frame_params.mv_precision 1).
    public var searchesSubpelMotion = false
    /// Tiles in 128×128-superblock units (the stream's are), so that the analysis's tiles are
    /// the bitstream's; the analysis itself stays 64×64.
    public var largeSuperblocks = false
    /// Inter frames search no intra modes for a block whose motion-compensated residual
    /// quantizes to nothing (libaom realtime's rule; on).
    public var interSkipsIntra = true
    /// > 0: inter frames cost no inter RD for a block whose best candidate's SAD passes this many
    /// times its SAD to its own mean (GpParams.interGate); 0: off.
    public var interGate: Float = 0
    /// The inter gate only in pictures coding more than this share of their superblocks.
    public var interGateOverShare = 0.5
    /// Inter frames' analysis effort (nil: `preset`'s): their intra blocks matter less, as
    /// most of the picture is copied or predicted from the previous one.
    public var interPreset: Preset?
    /// Inter frames coding more than `interGateOverShare` of their superblocks analyze only these
    /// shapes (GpParams.shapeMask bits; nil: their preset's). Fewer shapes cost a little more of
    /// such a picture's bytes for less analysis (BENCHMARKS "fewer shapes in mostly new pictures").
    public var newPictureShapeMask: Int32?
    /// One mostly-new picture's analysis made cheaper (`beginPartition(newPicture:)`; the hybrid
    /// encoder's `newPictureEffort`): each field set replaces the encoder's own for that picture.
    public struct NewPictureAnalysis: Sendable, Equatable {
        /// The shapes analyzed (GpParams.shapeMask bits), in place of `newPictureShapeMask`.
        public var shapeMask: Int32?
        /// The learned pruning's level and mode eps, in place of `learnedPrune`'s.
        public var eps: Float?, modeEps: Float?
        /// The analysis's effort, in place of `interPreset`'s (its shapes still `shapeMask`'s or
        /// `newPictureShapeMask`'s).
        public var preset: Preset?
        /// The motion search's quarter samples, in place of `searchesSubpelMotion` (false: whole
        /// samples; the frame's header must say so).
        public var subpel: Bool?
        public init(shapeMask: Int32? = nil, eps: Float? = nil, modeEps: Float? = nil, preset: Preset? = nil, subpel: Bool? = nil) {
            (self.shapeMask, self.eps, self.modeEps, self.preset, self.subpel) = (shapeMask, eps, modeEps, preset, subpel)
        }
    }
    /// GPU closed-loop pipeline (`k_recon`), compiled lazily on first `AV1MetalEncoder.encode`
    /// (`closedLoop: true`): `AV1HybridEncoder` runs the closed loop on the CPU and never uses it.
    private var reconState: (any MTLComputePipelineState)?
    func reconPipeline() throws -> any MTLComputePipelineState {
        analysisLock.lock()
        defer { analysisLock.unlock() }
        if let p = reconState { return p }
        guard let f = library.makeFunction(name: "k_recon") else { throw Failure.metal("no k_recon") }
        let p = try Self.pipeline(f, threads: Self.reconThreads, device: device)
        reconState = p
        return p
    }
    let mlStats: any MTLComputePipelineState, mlCell: any MTLComputePipelineState
    let mlTree: any MTLComputePipelineState, mlList: any MTLComputePipelineState, mlMode: any MTLComputePipelineState
    var params: GpParams

    /// Learned pruning of the analysis (k_ml.h). A small network per 8×8
    /// cell, trained offline on the full search's choices
    /// (rust/av1/examples/prune_train.rs), says which tree level the search
    /// will choose; the cell keeps its likeliest levels until all but `eps` of
    /// the probability is kept, and the analysis skips the shapes of levels no
    /// cell of a node keeps (repaired so each cell's levels stay reachable).
    /// The variance rule then stands aside. A second network per node (with
    /// its gradients' orientations) picks the luma modes the node's blocks
    /// screen, of the 13. Only in pictures of at least
    /// `learnedPruneMinSuperblocks` that code more than `overShare` of their
    /// superblocks (key frames count as all). Retrain with scripts/train-pruner
    /// (BENCHMARKS.md has what each model buys). nil: off (the hybrid encoder
    /// turns it on).
    public var learnedPrune: LearnedPrune? {
        didSet {
            func buffer(_ w: [Float]) -> (any MTLBuffer)? {
                w.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }
            }
            mlWeights = learnedPrune.flatMap { buffer($0.levelWeights) }
            mlModeWeights = learnedPrune?.modeWeights.flatMap { buffer($0) }
            mlChromaWeights = learnedPrune?.chromaWeights.flatMap { buffer($0) }
        }
    }
    /// The learned pruning's models and settings (k_ml.h; AV1PrunerWeights has the shipped ones).
    public struct LearnedPrune: Sendable {
        /// The level model (ML_FLOATS): which tree levels each 8×8 cell keeps.
        public var levelWeights: [Float]
        /// A cell keeps its likeliest levels until all but this much probability is kept.
        public var eps: Float
        /// The mode model (ML_MODE_FLOATS), or nil: every node's blocks screen all 13 modes.
        public var modeWeights: [Float]?
        /// A node keeps its likeliest modes until all but this much probability is kept.
        public var modeEps: Float
        /// The chroma model (ML_CHROMA_FLOATS), or nil: every leaf screens all its chroma modes, and CfL.
        public var chromaWeights: [Float]?
        /// A leaf keeps its likeliest chroma modes (and CfL) until all but this much is kept.
        public var chromaEps: Float
        /// Only in pictures coding more than this share of their superblocks, or (with
        /// `minCoded`) at least that many of them.
        public var overShare: Double
        public var minCoded: Int?
        public init(levelWeights: [Float], eps: Float, modeWeights: [Float]?, modeEps: Float,
                    chromaWeights: [Float]? = nil, chromaEps: Float = 0.02, overShare: Double, minCoded: Int? = nil) {
            (self.levelWeights, self.eps, self.modeWeights, self.modeEps) = (levelWeights, eps, modeWeights, modeEps)
            (self.chromaWeights, self.chromaEps, self.overShare, self.minCoded) = (chromaWeights, chromaEps, overShare, minCoded)
        }
    }
    var mlWeights: (any MTLBuffer)?, mlModeWeights: (any MTLBuffer)?, mlChromaWeights: (any MTLBuffer)?
    /// Learned pruning's least picture: 1440p (920 superblocks) and up, where
    /// it takes 8–22 % off the GPU's analysis at the same bytes (±0.3 %). At
    /// 1080p it costs up to 0.7 % of bytes for less (BENCHMARKS "learned
    /// pruning's statistics in one pass").
    public var learnedPruneMinSuperblocks = 900
    /// Training data for the learned pruning (`glassact-bench av1seq --dump-partition`):
    /// `partition` also returns the DP's per-node costs and every analyzed block's best mode.
    public var dumpsTrainingData = false
    /// GPU time of the last picture's command buffer (analysis, DP, closed loop).
    public private(set) var lastGPUSeconds: Double = 0

    /// The last picture's GPU time by stage (when `profilesStages` is on), and
    /// its wall-clock time from the first dispatch to the last completion.
    public struct StageTimes: Sendable {
        public var analysis = 0.0, partition = 0.0, closedLoop = 0.0, wall = 0.0
        /// When profiling an inter frame: the motion search (k_proj and k_me) and the inter
        /// candidates (k_inter, every shape), in seconds; not in `analysis`.
        public var motionSearch = 0.0, interSearch = 0.0
        /// Closed-loop dispatches that must run one after another.
        public var wavefrontSteps = 0
        /// When profiling: each block shape's analysis (by bsize) and the leaf decisions, in seconds.
        public var shapes: [Int: Double] = [:]
        public var leaves = 0.0
        /// When profiling a picture with learned pruning: its network and fix-up, in seconds.
        public var mlPrune = 0.0
        public init() {}
    }
    /// Runs each stage in its own command buffer so it can be timed, which
    /// adds a little latency between stages. For measurement.
    public var profilesStages = false
    /// Uniform tiles, as log2 of the columns and rows (-1: the fewest legal).
    /// Tiles run the closed loop's wavefronts side by side, and cost the
    /// bits of contexts that don't cross them.
    public var tiling: (columnsLog2: Int, rowsLog2: Int) = (-1, -1)
    public private(set) var lastStages = StageTimes()

    public init(device: any MTLDevice, kernels: AV1Kernels = .shipped) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else { throw Failure.metal("no command queue") }
        self.queue = queue
        guard let readEvent = device.makeSharedEvent() else { throw Failure.metal("no shared event") }
        self.readEvent = readEvent
        guard let gate = device.makeSharedEvent() else { throw Failure.metal("no shared event") }
        self.gate = gate
        let library = try kernels.library("encoder", device: device)
        self.library = library
        self.analysisUsesMatrixUnits = try Self.forwardMMAIsExact(device: device, library: library)
        self.forwardMatrices = try Self.makeForwardMatrices(device: device, library: library)
        self.leafRates = try Self.makeTable("k_leaf_rates", floats: 256 * 4096, device: device, library: library)
        // Compile the fixed encoder pipelines in parallel across CPU cores (`MTLDevice` and
        // `MTLLibrary` pipeline compilation is thread-safe and CPU-bound on cold caches).
        let interConstants = MTLFunctionConstantValues()
        var interMMA = analysisUsesMatrixUnits
        interConstants.setConstantValue(&interMMA, type: .bool, index: 1)
        var interSpecs: [(bsize: Int, function: any MTLFunction, blocks: Int, threads: Int)] = []
        for (bsize, size) in Self.blockSizes.enumerated() where size.w >= 8 && size.h >= 8 {
            let prefix = "k_inter_\(size.w)x\(size.h)_w"  // as k_analysis's names
            guard let name = library.functionNames.first(where: { $0.hasPrefix(prefix) }) else { throw Failure.metal("no \(prefix)…") }
            // _w<NW>, _w1t<NT> (a block on NT threads) or _w<NW>p<B> (B blocks a SIMD-group)
            let suffix = name.dropFirst(prefix.count)
            let packed = suffix.split(separator: "p").compactMap { Int($0) }
            let parts = suffix.split(separator: "t").compactMap { Int($0) }
            guard let warps = packed.count > 1 ? packed.first : parts.first else { throw Failure.metal("no \(prefix)…") }
            let function = try library.makeFunction(name: name, constantValues: interConstants)
            let perBlock = packed.count > 1 ? 32 : parts.count > 1 ? parts[1] : 32
            let blocks = packed.count > 1 ? warps * packed[1] : warps  // a threadgroup's
            interSpecs.append((bsize, function, blocks, warps * perBlock))
        }
        // (k_me without its seed constant: k_me_seed is `motionSearch(seeded:)`'s)
        let meFunction = try library.makeFunction(name: "k_me", constantValues: MTLFunctionConstantValues())
        let namedSpecs: [(name: String, threads: Int)] = [
            ("k_proj_sums", 128), ("k_inter_sad", 128), ("k_proj", 256),
            ("k_leaf_out", 256), ("k_chroma420", 256), ("k_proxy8", 256), ("k_leaf_scan", 1024),
            ("k_leaf_small", Self.leafSmallThreads), ("k_leaf", Self.leafThreads),
            ("k_ml_stats", 64), ("k_ml_cell", 64), ("k_ml_tree", 64), ("k_ml_list", 64), ("k_ml_mode", 64),
            ("k_dp", 128),
        ]
        var coreJobs: [(function: any MTLFunction, threads: Int)] = interSpecs.map { ($0.function, $0.threads) }
        coreJobs.append((meFunction, 128))
        for spec in namedSpecs {
            guard let f = library.makeFunction(name: spec.name) else { throw Failure.metal("no \(spec.name)") }
            coreJobs.append((f, spec.threads))
        }
        guard library.makeFunction(name: "k_recon") != nil else { throw Failure.metal("no k_recon") }
        let built = try Self.compilePipelines(coreJobs, device: device)
        var inter: [Int: (pipeline: any MTLComputePipelineState, blocks: Int, threads: Int)] = [:]
        for (i, spec) in interSpecs.enumerated() {
            inter[spec.bsize] = (built[i], spec.blocks, spec.threads)
        }
        self.inter = inter
        let base = interSpecs.count
        motionSearch = built[base]
        projectionSums = built[base + 1]
        candidateSAD = built[base + 2]
        projectionSearch = built[base + 3]
        leafOut = built[base + 4]
        chroma420 = built[base + 5]
        proxy8 = built[base + 6]
        leafScan = built[base + 7]
        leafSmall = built[base + 8]
        leaf = built[base + 9]
        (mlStats, mlCell, mlTree, mlList, mlMode) = (built[base + 10], built[base + 11], built[base + 12], built[base + 13], built[base + 14])
        dp = built[base + 15]
        params = Self.defaultParams()
    }

    /// The analysis kernels, general or at the fixed settings (`analysisSets`), compiled the first
    /// time they're asked for (in parallel across CPU cores).
    func analysisKernels(fixed: Bool) throws -> AnalysisKernels {
        analysisLock.lock()
        defer { analysisLock.unlock() }
        if let kernels = analysisSets[fixed ? 1 : 0] { return kernels }
        let values = MTLFunctionConstantValues()
        var value = fixed
        values.setConstantValue(&value, type: .bool, index: 0)
        var mma = analysisUsesMatrixUnits
        values.setConstantValue(&mma, type: .bool, index: 1)
        var simdSpecs: [(bsize: Int, function: any MTLFunction, warps: Int, threads: Int)] = []
        for (bsize, size) in Self.blockSizes.enumerated() where size.w > 0 {
            // k_analysis_<W>x<H>_w<NW>: NW blocks a threadgroup, a SIMD-group each; or _w1t<NT>: a
            // block a threadgroup, on NT threads
            let prefix = "k_analysis_\(size.w)x\(size.h)_w"
            guard let name = library.functionNames.first(where: { $0.hasPrefix(prefix) }) else { throw Failure.metal("no \(prefix)…") }
            let parts = name.dropFirst(prefix.count).split(separator: "t").compactMap { Int($0) }
            guard let warps = parts.first else { throw Failure.metal("no \(prefix)…") }
            let function = try library.makeFunction(name: name, constantValues: values)
            let perBlock = parts.count > 1 ? parts[1] : 32
            simdSpecs.append((bsize, function, warps, warps * perBlock))
        }
        var smallSpecs: [(bsize: Int, function: any MTLFunction)] = []
        for (bsize, size) in Self.blockSizes.enumerated() where size.w > 0 && size.w * size.h <= Self.smallMaxPixels {
            let function = try library.makeFunction(name: "k_analysis_small_\(size.w)x\(size.h)", constantValues: values)
            smallSpecs.append((bsize, function))
        }
        let jobs: [(function: any MTLFunction, threads: Int)] =
            simdSpecs.map { ($0.function, $0.threads) } + smallSpecs.map { ($0.function, Self.smallThreads) }
        let built = try Self.compilePipelines(jobs, device: device)
        var simd: [Int: (pipeline: any MTLComputePipelineState, warps: Int, threads: Int)] = [:]
        for (i, spec) in simdSpecs.enumerated() {
            simd[spec.bsize] = (built[i], spec.warps, spec.threads)
        }
        var small: [Int: any MTLComputePipelineState] = [:]
        for (i, spec) in smallSpecs.enumerated() {
            small[spec.bsize] = built[simdSpecs.count + i]
        }
        let kernels = AnalysisKernels(simd: simd, small: small)
        analysisSets[fixed ? 1 : 0] = kernels
        return kernels
    }

    /// Compiles compute pipelines in parallel across CPU cores (preserving order).
    static func compilePipelines(_ jobs: [(function: any MTLFunction, threads: Int)],
                                 device: any MTLDevice) throws -> [any MTLComputePipelineState] {
        guard jobs.count > 1 else {
            return try jobs.map { try Self.pipeline($0.function, threads: $0.threads, device: device) }
        }
        final class Box: @unchecked Sendable {
            let device: any MTLDevice
            let jobs: [(function: any MTLFunction, threads: Int)]
            let lock = NSLock()
            var results: [Result<any MTLComputePipelineState, any Error>?]
            init(device: any MTLDevice, jobs: [(function: any MTLFunction, threads: Int)]) {
                self.device = device
                self.jobs = jobs
                self.results = Array(repeating: nil, count: jobs.count)
            }
        }
        let box = Box(device: device, jobs: jobs)
        DispatchQueue.concurrentPerform(iterations: jobs.count) { i in
            let job = box.jobs[i]
            let r = Result<any MTLComputePipelineState, any Error> {
                try Self.pipeline(job.function, threads: job.threads, device: box.device)
            }
            box.lock.withLock { box.results[i] = r }
        }
        return try box.results.map { try $0!.get() }
    }

    /// A pipeline compiled for exactly the threads its threadgroups have: the
    /// compiler then gives each thread more registers than the 1024-thread
    /// default allows.
    static func pipeline(_ function: any MTLFunction, threads: Int, device: any MTLDevice) throws -> any MTLComputePipelineState {
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        descriptor.maxTotalThreadsPerThreadgroup = threads
        let pipeline = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
        if reportsPipelines {
            FileHandle.standardError.write(("pipeline \(function.name) threads \(threads) max \(pipeline.maxTotalThreadsPerThreadgroup)"
                + " width \(pipeline.threadExecutionWidth) threadgroup \(pipeline.staticThreadgroupMemoryLength) B\n").data(using: .utf8)!)
        }
        return pipeline
    }

    /// A plane's destination and source for a copy in bands on several threads: each band writes
    /// lines of its own, so they don't race.
    struct Lines: @unchecked Sendable {
        let to: UnsafeMutablePointer<UInt8>, from: UnsafePointer<UInt8>
    }
    struct Lines16: @unchecked Sendable {
        let to: UnsafeMutablePointer<UInt16>, from: UnsafePointer<UInt16>
    }
    /// A source plan's marks (`sourcePlan`), across the copy's threads.
    struct Marks: @unchecked Sendable {
        let marks: UnsafeBufferPointer<UInt8>
        init(_ marks: UnsafeBufferPointer<UInt8>) { self.marks = marks }
    }

    /// GA_PIPELINES (diagnostics): each pipeline's threads and static threadgroup memory on
    /// stderr as it's made (BENCHMARKS "where a new 5K picture's period goes, kernel by kernel").
    /// Metal reports no registers or spills; Instruments' spill events give the spills.
    static let reportsPipelines = ProcessInfo.processInfo.environment["GA_PIPELINES"] != nil

    /// AV1's block sizes in pixels, by `bsize` (128-pixel sizes unused: 0).
    static let blockSizes: [(w: Int, h: Int)] = [
        (4, 4), (4, 8), (8, 4), (8, 8), (8, 16), (16, 8), (16, 16), (16, 32), (32, 16), (32, 32), (32, 64),
        (64, 32), (64, 64), (0, 0), (0, 0), (0, 0), (4, 16), (16, 4), (8, 32), (32, 8), (16, 64), (64, 16),
    ]

    /// Threads per closed-loop threadgroup (k_recon's RC_NT), and the global
    /// scratch each one needs (RC_CTA_BIG_BYTES: 4 × RcBigScr + 8 kept 32×32 levels).
    static let reconThreads = 128
    static let reconScratchBytes = 4 * (64 * 64 * 2 + 32 * 65 * 4 + 32 * 32 * 2) + 8 * 32 * 32 * 2

    /// av1gpu's speed presets (encoder/apps/av1gpu.cpp), each searching less
    /// than the one before. Their tilings are `tiling`'s to choose here, and
    /// `slow`'s exhaustive loop-filter searches aren't ported.
    public enum Preset: String, CaseIterable, Sendable {
        /// Closed-loop tx-size search, every tx type for every re-checked
        /// candidate, K 6, filter intra.
        case slow
        /// Everything at av1gpu's defaults (K 4, tx search in the analysis).
        case base
        /// No 4:1 shapes, K 2, no tx search in the analysis.
        case fast
        /// + flat-region pruning, one closed-loop candidate.
        case faster
        /// + no 32×64 / 64×32, 2× subsampled screening for ≥ 16×16, K 1:
        /// av1gpu's default.
        case turbo
        /// + no 4×4 / 4×8 / 8×4, no closed-loop tx search, one chroma candidate.
        case turbo2
        /// + no angle deltas.
        case turbo3
    }

    /// The search effort; `base` by default.
    public var preset: Preset = .base {
        didSet { params = Self.params(for: preset) }
    }

    static func params(for preset: Preset) -> GpParams {
        var p = defaultParams()
        switch preset {
        case .base:
            break
        case .slow:
            p.txSizeSearch = 1; p.txAllCL = 1; p.K = 6; p.Krecheck = 6; p.filterIntra = 1
        case .fast:
            p.shapeMask = 0x1FFF; p.K = 2; p.Krecheck = 2; p.txSearch = 0
        case .faster:
            p.shapeMask = 0x1FFF; p.K = 2; p.Krecheck = 1; p.txSearch = 0; p.pruneFlat = 1
        case .turbo, .turbo2, .turbo3:
            p.shapeMask = 0x13FF; p.K = 1; p.Krecheck = 1; p.txSearch = 0; p.pruneFlat = 1; p.screenSub = 2
            if preset != .turbo { p.shapeMask = 0x13F8; p.txSearchCL = 0; p.uvK = 1 }
            if preset == .turbo3 { p.deltas = 0; p.uvDeltas = 0 }
        }
        return p
    }

    /// av1gpu's base configuration (GpConfig), without the small-shape kernel.
    static func defaultParams() -> GpParams {
        var p = GpParams()
        p.lambdaMul = 1
        p.satdLambda = 1
        p.rnd = 0.375; p.zbin = 0.656
        p.rndC = 0.375; p.zbinC = 0.656
        p.K = 4
        p.Krecheck = 2
        p.txSearch = 1
        p.txSearchCL = 1
        p.deltas = 1
        p.cfl = 1
        p.uvK = 2
        p.shapeMask = 0x3F_1FFF  // all 19 sizes
        p.partMask8 = 0xF
        p.partMaskN = 0x3FF
        p.maxPart = 64
        p.uvOverheadBits = 1.5
        p.splitBias = 1
        p.lambdaCMul = 1
        p.smallKernel = 1
        p.pruneMinArea = 1024
        p.screenSub = 1
        p.uvDeltas = 1
        return p
    }

    /// The analysis and the partition DP of one 8-bit 4:2:0 picture (planes
    /// tightly packed: Y width × height, U and V half that, rounded up).
    public func partition(y: UnsafePointer<UInt8>, u: UnsafePointer<UInt8>, v: UnsafePointer<UInt8>,
                          width: Int, height: Int, qindex: Int) throws -> Partition {
        let run = try Run(encoder: self, y: y, u: u, v: v, width: width, height: height, qindex: qindex, closedLoop: false)
        try run.execute(closedLoop: false)
        let (blocks, types, inter) = run.leafBlocks()
        var part = Partition(blocks: blocks, lumaTxTypes: types, hasChroma: run.decidesLeaves, tiles: run.tiles, inter: inter)
        if let b = run.nodeCostBuffer {
            part.nodeCosts = Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Float.self), count: b.length / 4))
            let results = run.blockResults.contents().assumingMemoryBound(to: GpBlockRes.self)
            for s in 0..<Int(GP_NSHAPES) where run.shapeColumns[s] > 0 {
                let columns = Int(run.shapeColumns[s]), count = Int(run.shTotal[s])
                let modes = (0..<count).map { k -> UInt8 in
                    let r = results[Int(run.shapeOffset[s]) + k]
                    return r.ncand > 0 ? r.cand.0 : 255
                }
                part.blockModes.append((s, columns, count / columns, modes))
            }
        }
        return part
    }

    /// A picture's analysis and partition DP, running on the GPU: the caller
    /// overlaps other work with it, then waits.
    public final class PendingPartition: @unchecked Sendable {
        let run: Run
        /// Superblocks whose analysis the previous picture's stands for.
        public var keptSuperblocks: Int { run.keptSuperblocks }
        let commands: (any MTLCommandBuffer)?

        init(run: Run, commands: (any MTLCommandBuffer)?) {
            self.run = run
            self.commands = commands
        }

        /// The partition, once the GPU is done. With `keepsSource` false the analysis's source
        /// isn't handed to the encoder's pool here: the caller hands it on with `keepSource` once
        /// it's done with it (`AV1HybridEncoder` reads partitions on a thread of its own, ahead of
        /// the picture before's closed loop and filters, which still read that one's).
        public func wait(keepsSource: Bool = true) throws -> Partition {
            var gpuSeconds = 0.0
            if let commands {
                commands.waitUntilCompleted()
                if let error = commands.error { throw Failure.metal("\(error)") }
                var stages = StageTimes()
                stages.analysis = commands.gpuEndTime - commands.gpuStartTime
                if let early = run.motionCommands {  // (done before the rest: the queue's order)
                    early.waitUntilCompleted()
                    if let error = early.error { throw Failure.metal("\(error)") }
                    stages.analysis += early.gpuEndTime - early.gpuStartTime
                    AV1HybridEncoder.trace("motion gpu \(String(format: "%.3f %.3f", early.gpuStartTime * 1000, early.gpuEndTime * 1000)) seq \(run.seq)")
                }
                AV1HybridEncoder.trace("analysis gpu \(String(format: "%.3f %.3f", commands.gpuStartTime * 1000, commands.gpuEndTime * 1000)) seq \(run.seq)")
                run.encoder.lastStages = stages
                run.encoder.lastGPUSeconds = stages.analysis
                gpuSeconds = stages.analysis
            } else if !run.encoder.profilesStages {
                run.encoder.lastGPUSeconds = 0  // every SB kept: no GPU work
            }
            let (blocks, types, inter) = run.leafBlocks()
            let source = run.source
            let source16 = run.source16
            let pooled = run.poolSet
            if !pooled.isEmpty {  // the GPU is done with it (or never used it)
                if keepsSource { run.encoder.keepSource(pooled) }
                run.poolSet = []
            }
            run.source = []
            run.source16 = []
            return Partition(blocks: blocks, lumaTxTypes: types, hasChroma: run.decidesLeaves, tiles: run.tiles, inter: inter,
                             source: Array(source.prefix(3)), sourceStrides: [run.aw, run.aw / 2, run.aw / 2],
                             sourceChroma: Array(source.dropFirst(3)),
                             source16: source16, sourceStrides16: run.tenBit ? [run.aw, run.aw / 2, run.aw / 2] : [],
                             externalSource: run.externalSource, sourceOwner: run.sourceOwner,
                             pooledSource: pooled,
                             gpuSeconds: gpuSeconds)
        }
    }

    /// Starts `partition` without waiting for it. (With `profilesStages` on,
    /// the stages run to completion first.)
    /// `skip` (per 64×64, raster; with `reusesAnalysis`): superblocks the caller replaces,
    /// which aren't analyzed and come back as one 64×64 block each.
    /// `motion` (an inter frame's shift candidates, (dx, dy) pairs): search for motion
    /// from the last picture waited on, of the same size (its source); the partition
    /// then mixes inter blocks with intra ones (`Partition.inter`).
    /// `after` (nonzero): the analysis's GPU work also waits until `gate` reaches it.
    /// `chroma444`: `u` and `v` are a 4:4:4 picture's, `width` × `height`; the analysis decides
    /// from their 2×2 means, rounded (the picture's last chroma column and row repeated past an odd
    /// width or height), which the GPU makes (k_chroma420), and the partition carries the full
    /// planes padded (`Partition.sourceChroma`).
    public func beginPartition(y: UnsafePointer<UInt8>, u: UnsafePointer<UInt8>, v: UnsafePointer<UInt8>,
                               width: Int, height: Int, qindex: Int, skip: [UInt8]? = nil,
                               motion: [Int32]? = nil, sbQindex: [UInt8]? = nil, after gateValue: UInt64 = 0,
                               newPicture: NewPictureAnalysis? = nil, shapes: Int32? = nil,
                               removesShapes: Int32 = 0, chroma444: Bool = false,
                               source: SourceChange? = nil,
                               sourceBuffers: [any MTLBuffer]? = nil,
                               sourceOwner: (any AnyObject & Sendable)? = nil,
                               applyNewPictureAlways: Bool = false,
                               learnedPruneMinSuperblocks: Int? = nil,
                               learnedPruneOverShare: Double? = nil,
                               learnedPruneMinCoded: Int? = nil,
                               angleDeltasUpToShare: Double? = nil,
                               interGateOverShare: Double? = nil) throws -> PendingPartition {
        let run = try Run(encoder: self, y: y, u: u, v: v, width: width, height: height, qindex: qindex, closedLoop: false,
                          skip: skip, motion: motion, sbQindex: sbQindex, newPicture: newPicture, shapes: shapes,
                          removesShapes: removesShapes, chroma444: chroma444, source: source,
                          sourceBuffers: sourceBuffers, sourceOwner: sourceOwner,
                          applyNewPictureAlways: applyNewPictureAlways,
                          learnedPruneMinSuperblocks: learnedPruneMinSuperblocks,
                          learnedPruneOverShare: learnedPruneOverShare,
                          learnedPruneMinCoded: learnedPruneMinCoded,
                          angleDeltasUpToShare: angleDeltasUpToShare,
                          interGateOverShare: interGateOverShare)
        run.gateValue = gateValue
        return PendingPartition(run: run, commands: try run.execute(closedLoop: false, wait: false))
    }

    /// Starts `partition` for a 10-bit 4:2:0 picture (`UInt16` samples 0..=1023): `k_proxy8` converts
    /// the padded 10-bit planes to an 8-bit (`sample >> 2`) analysis proxy on the GPU so the analysis,
    /// DP, motion search, and learned pruner run at full 8-bit speed while `Partition.source16` carries
    /// the 10-bit padded buffers directly into the CPU closed loop and 10-bit Metal post-filters.
    public func beginPartition16(y: UnsafePointer<UInt16>, u: UnsafePointer<UInt16>, v: UnsafePointer<UInt16>,
                                 width: Int, height: Int, qindex: Int, skip: [UInt8]? = nil,
                                 motion: [Int32]? = nil, sbQindex: [UInt8]? = nil, after gateValue: UInt64 = 0,
                                 newPicture: NewPictureAnalysis? = nil, shapes: Int32? = nil,
                                 removesShapes: Int32 = 0,
                                 source: SourceChange? = nil,
                                 sourceBuffers: [any MTLBuffer]? = nil,
                                 sourceOwner: (any AnyObject & Sendable)? = nil,
                                 applyNewPictureAlways: Bool = false,
                                 learnedPruneMinSuperblocks: Int? = nil,
                                 learnedPruneOverShare: Double? = nil,
                                 learnedPruneMinCoded: Int? = nil,
                                 angleDeltasUpToShare: Double? = nil,
                                 interGateOverShare: Double? = nil) throws -> PendingPartition {
        let run = try Run(encoder: self, yRaw: UnsafeRawPointer(y), uRaw: UnsafeRawPointer(u), vRaw: UnsafeRawPointer(v),
                          width: width, height: height, qindex: qindex, closedLoop: false,
                          skip: skip, motion: motion, sbQindex: sbQindex, newPicture: newPicture, shapes: shapes,
                          removesShapes: removesShapes, chroma444: false, tenBit: true, source: source,
                          sourceBuffers: sourceBuffers, sourceOwner: sourceOwner,
                          applyNewPictureAlways: applyNewPictureAlways,
                          learnedPruneMinSuperblocks: learnedPruneMinSuperblocks,
                          learnedPruneOverShare: learnedPruneOverShare,
                          learnedPruneMinCoded: learnedPruneMinCoded,
                          angleDeltasUpToShare: angleDeltasUpToShare,
                          interGateOverShare: interGateOverShare)
        run.gateValue = gateValue
        return PendingPartition(run: run, commands: try run.execute(closedLoop: false, wait: false))
    }

    /// The whole encoder on one picture: decisions and reconstruction.
    public func encode(y: UnsafePointer<UInt8>, u: UnsafePointer<UInt8>, v: UnsafePointer<UInt8>,
                       width: Int, height: Int, qindex: Int) throws -> Encoded {
        let run = try Run(encoder: self, y: y, u: u, v: v, width: width, height: height, qindex: qindex)
        try run.execute(closedLoop: true)
        return try run.encoded()
    }

    /// One picture's buffers and dispatches.
    final class Run {
        let encoder: AV1MetalEncoder
        let width: Int, height: Int, qindex: Int
        let miCols: Int, miRows: Int, sbCols: Int, sbRows: Int, aw: Int, ah: Int
        var tiles = av1g_tiles()
        var buffers: [any MTLBuffer] = []
        var batch = GpBatch()
        /// The image has the fixed analysis's settings (`analysisIsFixed`).
        var imageIsFixed = false
        var shTotal = [UInt32](repeating: 0, count: Int(GP_NSHAPES))
        let rec: [any MTLBuffer]
        /// The padded source planes (the encoder's pool's, returned once a partition is read): Y, U
        /// and V as the analysis reads them (8-bit proxy for 10-bit), then a 4:4:4 picture's full-size U and V.
        var source: [any MTLBuffer] = []
        /// 10-bit padded `UInt16` source planes (`tenBit == true`), empty for 8-bit.
        var source16: [any MTLBuffer] = []
        /// The exact set of buffers owned by `encoder.sourcePool` to hand to `keepSource`.
        var poolSet: [any MTLBuffer] = []
        /// True when the primary source came directly from the caller's pooled shared `MTLBuffer`s (zero upload copy).
        let externalSource: Bool
        /// Strong references keeping externally pooled current and reference sources alive while GPU commands run.
        let sourceOwner: (any AnyObject & Sendable)?
        let keptRefOwner: (any AnyObject & Sendable)?
        /// `u` and `v` are full size (`beginPartition(chroma444:)`).
        let chroma444: Bool
        /// True when inputs are 10-bit `UInt16` planes converted on-GPU via `k_proxy8` to 8-bit analysis proxy.
        let tenBit: Bool
        let leaves: any MTLBuffer, leafCount: any MTLBuffer
        let sbOut: any MTLBuffer, oBlocks: any MTLBuffer, oBlockTxb: any MTLBuffer, oTxb: any MTLBuffer
        let oCoeffs: any MTLBuffer
        /// The analysis's result per (shape, position), and each shape's grid.
        let blockResults: any MTLBuffer
        let leafDecisions: any MTLBuffer
        /// An inter frame's: the motion search's result per (shape, position), and k_me's per 16×16.
        let interResults: any MTLBuffer
        let meBest: (any MTLBuffer)?
        var isInter: Bool { meBest != nil }
        /// Superblocks whose analysis the previous picture's stands for (`reusesAnalysis`).
        let keptSuperblocks: Int
        /// With `reusesAnalysis`, the superblocks to analyze (the rest are kept).
        let staleSuperblocks: Int?
        /// The superblocks the analysis's choices by size (the kernel a shape takes, the motion
        /// projections' table) count: `staleSuperblocks`, or every SB on a cache's first inter
        /// frame (`AnalysisCache.firstWithSkip`), which used to analyze them all.
        let choiceSuperblocks: Int?
        /// The list of every SB's leaves and the leaf kernels' indirect dispatches (k_leaf_small's,
        /// then k_leaf's), and the leaves k_leaf_small leaves to k_leaf.
        let leafOffsets: any MTLBuffer, leafDispatch: any MTLBuffer, leafRest: any MTLBuffer
        let decidesLeaves: Bool
        /// SBs the caller replaces (`beginPartition(skip:)`): the partition gives each one block.
        let skipped: [UInt8]?
        /// Its motion search reads the picture before's seeds (GpImage.meSeedIn).
        var seedsMotion = false
        /// A mostly-new inter frame's (or fast key frame's) cheaper analysis (`beginPartition(newPicture:)`), or nil.
        let newPictureAnalysis: NewPictureAnalysis?
        /// True when `newPictureAnalysis` was forced on for this picture (fast key frame or `minCoded` inter frame).
        let applyNewPictureAlways: Bool
        /// Per-picture threshold overrides (defaulting to the encoder's properties).
        let effectiveAngleDeltasUpToShare: Double
        let effectiveInterGateOverShare: Double
        /// Shape mask resolved in `init` so `execute` always agrees with the allocated grids.
        let resolvedShapeMask: Int32
        /// The shapes this picture's analysis tries in place of every other rule's
        /// (`beginPartition(shapes:)`), or nil.
        let shapesOverride: Int32?
        /// The shapes this picture's analysis leaves out of whichever it would try
        /// (`beginPartition(removesShapes:)`): GpParams.shapeMask bits.
        let shapesRemoved: Int32
        /// Learned pruning's buffers, when this picture uses it: per-8x8 skip flags (4 levels),
        /// node statistics (per level from `mlBases`), the cells' kept levels, the small shapes'
        /// lists and their counts.
        var mlMask: (any MTLBuffer)?
        var mlStatsBuffer: (any MTLBuffer)?, mlKeep: (any MTLBuffer)?, mlListBuffer: (any MTLBuffer)?, mlCounts: (any MTLBuffer)?
        var mlBases: [UInt32] = []
        /// The mode model's per-node masks (from `mlModeBases` per level), when it runs.
        var mlModes: (any MTLBuffer)?
        var mlModeBases: [UInt32] = []
        /// `dumpsTrainingData`: the DP's per-node costs (GP_DP_DEBUG floats per SB).
        var nodeCostBuffer: (any MTLBuffer)?
        var shapeOffset = [UInt32](repeating: 0, count: Int(GP_NSHAPES)), shapeColumns = [Int32](repeating: 0, count: Int(GP_NSHAPES))
        /// Wavefront steps: superblocks whose left and above-right neighbours are done.
        var steps: [[UInt32]] = []
        /// This analysis's place in the encoder's order (`readEvent`).
        let seq: UInt64
        /// `gate`'s value its GPU work waits for (0: none).
        var gateValue: UInt64 = 0
        /// Where its partition is read from (k_leaf_out's), or nil: the analysis's buffers.
        let readout: Readout?
        /// With `splitsMotion`: the motion search's command buffer, ahead of the rest's.
        var motionCommands: (any MTLCommandBuffer)?
        /// `readEvent`'s value its GPU work waits for: the reads of the analyses whose buffers it
        /// overwrites (its readout's last user, two before; the one before if that one reads the
        /// analysis's own).
        let waitsForRead: UInt64
        /// The cache it keeps results in, and its SBs' kept flags (the cache's `keep` then).
        let cacheRef: AnalysisCache?
        let keptFlags: (any MTLBuffer)?

        /// With `closedLoop` false the closed loop's buffers (reconstruction,
        /// maps, contexts, outputs, scratch) are left out: a partition needs none.
        convenience init(encoder: AV1MetalEncoder, y: UnsafePointer<UInt8>, u: UnsafePointer<UInt8>, v: UnsafePointer<UInt8>,
                         width: Int, height: Int, qindex: Int, closedLoop: Bool = true, skip: [UInt8]? = nil,
                         motion: [Int32]? = nil, sbQindex: [UInt8]? = nil, newPicture: NewPictureAnalysis? = nil,
                         shapes: Int32? = nil, removesShapes: Int32 = 0, chroma444: Bool = false,
                         source sourceChange: SourceChange? = nil,
                         sourceBuffers: [any MTLBuffer]? = nil,
                         sourceOwner: (any AnyObject & Sendable)? = nil,
                         applyNewPictureAlways: Bool = false,
                         learnedPruneMinSuperblocks: Int? = nil,
                         learnedPruneOverShare: Double? = nil,
                         learnedPruneMinCoded: Int? = nil,
                         angleDeltasUpToShare: Double? = nil,
                         interGateOverShare: Double? = nil) throws {
            try self.init(encoder: encoder, yRaw: UnsafeRawPointer(y), uRaw: UnsafeRawPointer(u), vRaw: UnsafeRawPointer(v),
                          width: width, height: height, qindex: qindex, closedLoop: closedLoop, skip: skip,
                          motion: motion, sbQindex: sbQindex, newPicture: newPicture, shapes: shapes,
                          removesShapes: removesShapes, chroma444: chroma444, tenBit: false, source: sourceChange,
                          sourceBuffers: sourceBuffers, sourceOwner: sourceOwner,
                          applyNewPictureAlways: applyNewPictureAlways,
                          learnedPruneMinSuperblocks: learnedPruneMinSuperblocks,
                          learnedPruneOverShare: learnedPruneOverShare,
                          learnedPruneMinCoded: learnedPruneMinCoded,
                          angleDeltasUpToShare: angleDeltasUpToShare,
                          interGateOverShare: interGateOverShare)
        }

        init(encoder: AV1MetalEncoder, yRaw: UnsafeRawPointer, uRaw: UnsafeRawPointer, vRaw: UnsafeRawPointer,
             width: Int, height: Int, qindex: Int, closedLoop: Bool = true, skip: [UInt8]? = nil,
             motion: [Int32]? = nil, sbQindex: [UInt8]? = nil, newPicture: NewPictureAnalysis? = nil,
             shapes: Int32? = nil, removesShapes: Int32 = 0, chroma444: Bool = false, tenBit: Bool = false,
             source sourceChange: SourceChange? = nil,
             sourceBuffers: [any MTLBuffer]? = nil,
             sourceOwner: (any AnyObject & Sendable)? = nil,
             applyNewPictureAlways: Bool = false,
             learnedPruneMinSuperblocks: Int? = nil,
             learnedPruneOverShare: Double? = nil,
             learnedPruneMinCoded: Int? = nil,
             angleDeltasUpToShare: Double? = nil,
             interGateOverShare: Double? = nil) throws {
            // (the GPU's closed loop codes 8-bit 4:2:0)
            guard !(chroma444 && closedLoop) else { throw Failure.metal("the GPU's closed loop is 4:2:0 only") }
            guard !(tenBit && (closedLoop || chroma444)) else { throw Failure.metal("10-bit analysis proxy is 4:2:0 partition only") }
            self.encoder = encoder
            self.chroma444 = chroma444
            self.tenBit = tenBit
            self.applyNewPictureAlways = applyNewPictureAlways
            self.effectiveAngleDeltasUpToShare = angleDeltasUpToShare ?? encoder.angleDeltasUpToShare
            self.effectiveInterGateOverShare = interGateOverShare ?? encoder.interGateOverShare
            shapesOverride = shapes
            shapesRemoved = removesShapes
            encoder.runCount += 1
            seq = encoder.runCount
            self.width = width
            self.height = height
            self.qindex = qindex
            skipped = skip
            if applyNewPictureAlways {
                newPictureAnalysis = newPicture
            } else {
                // (an inter frame's that codes more than `interGateOverShare` of its superblocks)
                let gateShare = effectiveInterGateOverShare
                newPictureAnalysis = skip.flatMap { m in
                    Double(m.count(where: { $0 == 0 })) > gateShare * Double(max(1, m.count)) ? newPicture : nil
                }
            }
            miCols = 2 * ((width + 7) >> 3)
            miRows = 2 * ((height + 7) >> 3)
            sbCols = (miCols + 15) >> 4
            sbRows = (miRows + 15) >> 4
            aw = sbCols * 64
            ah = sbRows * 64
            let device = encoder.device
            var made: [any MTLBuffer] = []
            func make(_ length: Int) throws -> any MTLBuffer {
                guard let b = device.makeBuffer(length: max(16, length), options: .storageModeShared)
                else { throw Failure.metal("no buffer of \(length) bytes") }
                memset(b.contents(), 0, b.length)
                made.append(b)
                return b
            }
            // one of learned pruning's buffers, kept by the encoder (its next picture's analysis waits
            // on the GPU until this one's is read: readEvent)
            func kept(_ slot: Int, _ length: Int) throws -> any MTLBuffer {
                let b = try encoder.mlBuffer(slot, length: length)
                made.append(b)
                return b
            }
            // source planes: bind externally pooled 64×64-aligned 4:2:0 shared MTLBuffers directly
            // with zero upload copy; otherwise pad to whole superblocks into `encoder.sourcePool`.
            self.keptRefOwner = encoder.referenceSourceOwner
            let (cw, ch) = chroma444 ? (width, height) : ((width + 1) / 2, (height + 1) / 2)
            let src: [any MTLBuffer]
            var recPlanes: [any MTLBuffer] = []
            if tenBit {
                let yBytes = aw * ah * 2, uvBytes = (aw / 2) * (ah / 2) * 2
                let proxyLengths = [aw * ah, aw / 2 * (ah / 2), aw / 2 * (ah / 2)]
                if let ext = sourceBuffers, width == aw, height == ah, ext.count == 3,
                   ext[0].length >= yBytes, ext[1].length >= uvBytes, ext[2].length >= uvBytes {
                    let proxy = try encoder.takeSource(proxyLengths, gpuWrites: [0, 1, 2])
                    src = proxy
                    source = proxy
                    source16 = ext
                    poolSet = proxy
                    self.externalSource = true
                    self.sourceOwner = sourceOwner
                    made += proxy
                    made += ext
                } else {
                    let all = try encoder.takeSource(proxyLengths + [yBytes, uvBytes, uvBytes], gpuWrites: [0, 1, 2])
                    let proxy = Array(all[0..<3]), planes16 = Array(all[3..<6])
                    src = proxy
                    source = proxy
                    source16 = planes16
                    poolSet = all
                    self.externalSource = false
                    self.sourceOwner = nil
                    made += all
                    let plan = encoder.sourcePlan(all, sourceChange, count: sbCols * sbRows)
                    let srcPlanes16: [(UnsafePointer<UInt16>, Int, Int)] = [
                        (yRaw.assumingMemoryBound(to: UInt16.self), width, height),
                        (uRaw.assumingMemoryBound(to: UInt16.self), cw, ch),
                        (vRaw.assumingMemoryBound(to: UInt16.self), cw, ch),
                    ]
                    for (p, (pixels, w, h)) in srcPlanes16.enumerated() {
                        let pw = p == 0 ? aw : aw / 2, ph = p == 0 ? ah : ah / 2
                        let d = planes16[p].contents().assumingMemoryBound(to: UInt16.self)
                        let lines = AV1MetalEncoder.Lines16(to: d, from: pixels)
                        if let plan {
                            let side = p == 0 ? 64 : 32, cols = sbCols, rows = sbRows
                            plan.withUnsafeBufferPointer { changed in
                                let changed = AV1MetalEncoder.Marks(changed)
                                DispatchQueue.concurrentPerform(iterations: rows) { band in
                                    let (d, pixels, marks) = (lines.to, lines.from, changed.marks)
                                    var n = 0
                                    for c in 0..<cols where marks[band * cols + c] != 0 { n += 1 }
                                    if 2 * n > cols {
                                        for row in band * side..<min(ph, band * side + side) {
                                            let sr = min(row, h - 1)
                                            let line = d + row * pw
                                            line.update(from: pixels + sr * w, count: w)
                                            (line + w).update(repeating: pixels[sr * w + w - 1], count: pw - w)
                                        }
                                        return
                                    }
                                    var c = 0
                                    while c < cols {
                                        guard marks[band * cols + c] != 0 else { c += 1; continue }
                                        let c0 = c
                                        while c < cols && marks[band * cols + c] != 0 { c += 1 }
                                        let x0 = c0 * side, x1 = min(c * side, pw), copied = min(x1, w) - x0
                                        for row in band * side..<min(ph, band * side + side) {
                                            let sr = min(row, h - 1)
                                            let line = d + row * pw
                                            if copied > 0 { (line + x0).update(from: pixels + sr * w + x0, count: copied) }
                                            if x1 > w { (line + max(w, x0)).update(repeating: pixels[sr * w + w - 1], count: x1 - max(w, x0)) }
                                        }
                                    }
                                }
                            }
                        } else {
                            DispatchQueue.concurrentPerform(iterations: (ph + 63) / 64) { band in
                                let (d, pixels) = (lines.to, lines.from)
                                for row in band * 64..<min(ph, band * 64 + 64) {
                                    let sr = min(row, h - 1)
                                    let line = d + row * pw
                                    line.update(from: pixels + sr * w, count: w)
                                    (line + w).update(repeating: pixels[sr * w + w - 1], count: pw - w)
                                }
                            }
                        }
                    }
                    encoder.noteSource(all, holds: sourceChange?.id)
                }
                for _ in 0..<3 { recPlanes.append(try make(16)) }
            } else if let ext = sourceBuffers, !chroma444, width == aw, height == ah,
               ext.count == 3,
               ext[0].length >= aw * ah,
               ext[1].length >= (aw / 2) * (ah / 2),
               ext[2].length >= (aw / 2) * (ah / 2) {
                src = ext
                self.externalSource = true
                self.sourceOwner = sourceOwner
                made += src
                source = src
                poolSet = []
                for p in 0..<3 {
                    recPlanes.append(try make(closedLoop ? (p == 0 ? aw * ah : aw / 2 * (ah / 2)) : 16))
                }
            } else {
                self.externalSource = false
                self.sourceOwner = nil
                let planes = [(yRaw.assumingMemoryBound(to: UInt8.self), width, height),
                              (uRaw.assumingMemoryBound(to: UInt8.self), cw, ch),
                              (vRaw.assumingMemoryBound(to: UInt8.self), cw, ch)]
                src = try encoder.takeSource([aw * ah, aw / 2 * (ah / 2), aw / 2 * (ah / 2)] + (chroma444 ? [aw * ah, aw * ah] : []),
                                             gpuWrites: chroma444 ? [1, 2] : [])
                made += src
                source = src
                poolSet = src
                // all of it, or (a set that holds a picture before this one) only the 64×64s that
                // changed since
                let plan = encoder.sourcePlan(src, sourceChange, count: sbCols * sbRows)
                for (p, (pixels, w, h)) in planes.enumerated() {
                    let full = p == 0 || chroma444
                    let pw = full ? aw : aw / 2, ph = full ? ah : ah / 2
                    let b = p == 0 || !chroma444 ? src[p] : src[2 + p]
                    let d = b.contents().assumingMemoryBound(to: UInt8.self)
                    let lines = AV1MetalEncoder.Lines(to: d, from: pixels)
                    if let plan {
                        // per row of 64×64s, its runs of changed ones (the padding with the last)
                        let side = full ? 64 : 32, cols = sbCols, rows = sbRows
                        plan.withUnsafeBufferPointer { changed in
                            let changed = AV1MetalEncoder.Marks(changed)
                            DispatchQueue.concurrentPerform(iterations: rows) { band in
                                let (d, pixels, marks) = (lines.to, lines.from, changed.marks)
                                // (a row of 64×64s mostly changed: its lines whole, one copy a line)
                                var n = 0
                                for c in 0..<cols where marks[band * cols + c] != 0 { n += 1 }
                                if 2 * n > cols {
                                    for row in band * side..<min(ph, band * side + side) {
                                        let sr = min(row, h - 1)
                                        let line = d + row * pw
                                        line.update(from: pixels + sr * w, count: w)
                                        (line + w).update(repeating: pixels[sr * w + w - 1], count: pw - w)
                                    }
                                    return
                                }
                                var c = 0
                                while c < cols {
                                    guard marks[band * cols + c] != 0 else { c += 1; continue }
                                    let c0 = c
                                    while c < cols && marks[band * cols + c] != 0 { c += 1 }
                                    let x0 = c0 * side, x1 = min(c * side, pw), copied = min(x1, w) - x0
                                    for row in band * side..<min(ph, band * side + side) {
                                        let sr = min(row, h - 1)
                                        let line = d + row * pw
                                        if copied > 0 { (line + x0).update(from: pixels + sr * w + x0, count: copied) }
                                        if x1 > w { (line + max(w, x0)).update(repeating: pixels[sr * w + w - 1], count: x1 - max(w, x0)) }
                                    }
                                }
                            }
                        }
                    } else {
                        // in bands of 64 lines on every core (a lone picture waits for this copy)
                        DispatchQueue.concurrentPerform(iterations: (ph + 63) / 64) { band in
                            let (d, pixels) = (lines.to, lines.from)
                            for row in band * 64..<min(ph, band * 64 + 64) {
                                let sr = min(row, h - 1)
                                let line = d + row * pw
                                line.update(from: pixels + sr * w, count: w)
                                (line + w).update(repeating: pixels[sr * w + w - 1], count: pw - w)
                            }
                        }
                    }
                    recPlanes.append(try make(closedLoop ? (p == 0 ? aw * ah : aw / 2 * (ah / 2)) : 16))
                }
                encoder.noteSource(src, holds: sourceChange?.id)
            }
            rec = recPlanes
            var tl = av1g_tiles()
            guard av1g_tile_layout_ex(UInt32(width), UInt32(height), Int32(encoder.tiling.columnsLog2),
                                      Int32(encoder.tiling.rowsLog2), encoder.largeSuperblocks ? 1 : 0, &tl) == AV1G_OK
            else { throw Failure.metal("tile layout \(encoder.tiling) for \(width)×\(height)") }

            var image = GpImage()
            image.W = Int32(width); image.H = Int32(height)
            image.MiCols = Int32(miCols); image.MiRows = Int32(miRows)
            image.sbCols = Int32(sbCols); image.sbRows = Int32(sbRows)
            image.baseQ = Int32(qindex)
            // delta-q: the analysis's λ per 64x64 from the picture's map (`sbQindex`)
            if let map = sbQindex, map.count == sbCols * sbRows {
                let q = try make(map.count)
                map.withUnsafeBytes { q.contents().copyMemory(from: $0.baseAddress!, byteCount: map.count) }
                image.sbQ = AV1MetalEncoder.address(q)
            }
            image.qctx = qindex <= 20 ? 0 : qindex <= 60 ? 1 : qindex <= 120 ? 2 : 3
            image.qm = (15, 15, 15)
            image.aw = Int32(aw); image.ah = Int32(ah)
            image.src = (AV1MetalEncoder.address(src[0]), AV1MetalEncoder.address(src[1]), AV1MetalEncoder.address(src[2]))
            image.spitch = (Int32(aw), Int32(aw / 2), Int32(aw / 2))
            image.rec = (AV1MetalEncoder.address(rec[0]), AV1MetalEncoder.address(rec[1]), AV1MetalEncoder.address(rec[2]))
            image.rpitch = image.spitch
            // learned pruning: in a picture that codes enough of itself (key frames: all)
            let codedSBs = skip.map { m in m.count(where: { $0 == 0 }) } ?? sbCols * sbRows
            let coded = Double(codedSBs) / Double(max(1, skip?.count ?? sbCols * sbRows))
            let mlMinSB = learnedPruneMinSuperblocks ?? encoder.learnedPruneMinSuperblocks
            if let lp = encoder.learnedPrune, encoder.mlWeights != nil,
               coded > (learnedPruneOverShare ?? lp.overShare)
                   || (learnedPruneMinCoded ?? lp.minCoded).map({ codedSBs >= $0 }) == true,
               sbCols * sbRows >= mlMinSB {
                let mask = try kept(0, aw / 8 * (ah / 8) * 4)
                mlMask = mask
                image.mlSkip = AV1MetalEncoder.address(mask)
                image.cols8 = Int32(aw / 8)
                var base: UInt32 = 0, nodes: UInt32 = 0
                for level in 0..<4 {
                    let n = 8 << level
                    mlBases.append(base)
                    mlModeBases.append(nodes)
                    base += UInt32((width / n) * (height / n) * 16)  // ML_STRIDE floats a node
                    nodes += UInt32((width / n) * (height / n))
                }
                mlStatsBuffer = try kept(1, Int(max(base, 1)) * 4)
                if let chroma = encoder.mlChromaWeights {
                    made.append(chroma)
                    image.mlChroma = AV1MetalEncoder.address(chroma)
                    image.mlChromaEps = lp.chromaEps
                }
                if encoder.mlModeWeights != nil {
                    let modes = try kept(2, Int(max(nodes, 1)) * 2)
                    mlModes = modes
                    image.mlModes = AV1MetalEncoder.address(modes)
                    image.mlModeBase = (mlModeBases[0], mlModeBases[1], mlModeBases[2], mlModeBases[3])
                }
                mlKeep = try kept(3, aw / 8 * (ah / 8))
                mlCounts = try make(Int(GP_NSHAPES) * 4)
            }
            image.tileCols = Int32(tl.cols); image.tileRows = Int32(tl.rows)
            let colStarts = withUnsafeBytes(of: tl.mi_col_starts) { Array($0.bindMemory(to: UInt32.self)) }
            let rowStarts = withUnsafeBytes(of: tl.mi_row_starts) { Array($0.bindMemory(to: UInt32.self)) }
            withUnsafeMutableBytes(of: &image.tileColStart) { d in
                for k in 0...Int(tl.cols) { d.storeBytes(of: Int32(colStarts[k]), toByteOffset: k * 4, as: Int32.self) }
            }
            withUnsafeMutableBytes(of: &image.tileRowStart) { d in
                for k in 0...Int(tl.rows) { d.storeBytes(of: Int32(rowStarts[k]), toByteOffset: k * 4, as: Int32.self) }
            }
            // closed-loop context maps: 5 per-4x4 maps, and per plane the coefficient contexts
            let mi = miCols * miRows, mi1 = (miCols >> 1) * (miRows >> 1)
            let maps = try make(closedLoop ? mi * 5 : 16)
            func at(_ b: any MTLBuffer, _ offset: Int) -> UnsafeMutablePointer<UInt8>? {
                UnsafeMutablePointer(bitPattern: UInt(b.gpuAddress) + UInt(offset))
            }
            image.mYMode = at(maps, 0); image.mUVMode = at(maps, mi); image.mSkip = at(maps, 2 * mi)
            image.mMiSize = at(maps, 3 * mi); image.mTx = at(maps, 4 * mi)
            let ctx = try make(closedLoop ? (mi + 2 * mi1) * 2 : 16)
            let ctxTotal = mi + 2 * mi1
            image.cLvl = (at(ctx, 0), at(ctx, mi), at(ctx, mi + mi1))
            image.cDc = (at(ctx, ctxTotal), at(ctx, ctxTotal + mi), at(ctx, ctxTotal + mi + mi1))

            // an inter frame: motion from the last picture's source (padded the same way)
            let last = motion == nil ? nil : encoder.referenceSource.flatMap { last in
                last.count >= 3 && last[0].length == src[0].length && last[1].length == src[1].length
                    && last[2].length == src[2].length && last[0] !== src[0] ? last : nil
            }
            // analysis grids: every enabled shape over the coded area (inter frames': interPreset's)
            let newPictureMask = newPictureAnalysis?.shapeMask ?? encoder.newPictureShapeMask
            let useNewPictureMask: Bool
            if skipped != nil {
                useNewPictureMask = newPictureMask != nil
                    && (applyNewPictureAlways
                        || Double(codedSBs) > effectiveInterGateOverShare * Double(max(1, skipped?.count ?? 1)))
            } else {
                useNewPictureMask = applyNewPictureAlways && newPictureAnalysis?.shapeMask != nil
            }
            let shapeMask = (shapesOverride ?? (useNewPictureMask ? newPictureMask!
                : last != nil ? encoder.interPreset.map { AV1MetalEncoder.params(for: $0).shapeMask } ?? encoder.params.shapeMask
                : encoder.params.shapeMask)) & ~shapesRemoved
            resolvedShapeMask = shapeMask
            var nbx = [Int32](repeating: 0, count: Int(GP_NSHAPES)), nby = nbx
            var shOff = [UInt32](repeating: 0, count: Int(GP_NSHAPES))
            var blkTotal: UInt32 = 0
            for s in 0..<Int(GP_NSHAPES) {
                shOff[s] = blkTotal
                let size = AV1MetalEncoder.blockSizes[s]
                guard size.w > 0, (shapeMask >> s) & 1 != 0 else { continue }
                nbx[s] = Int32((miCols * 4 + size.w - 1) / size.w)
                nby[s] = Int32((miRows * 4 + size.h - 1) / size.h)
                shTotal[s] = UInt32(nbx[s] * nby[s])
                blkTotal += shTotal[s]
            }
            if let motion, let last {
                made.append(last[0])
                image.ref = AV1MetalEncoder.address(last[0])
                let n = min(motion.count / 2, Int(GP_ME_CANDS))
                image.nMeCand = Int32(n)
                withUnsafeMutableBytes(of: &image.meCand) { d in
                    for k in 0..<(2 * n) { d.storeBytes(of: Int16(clamping: motion[k]), toByteOffset: 2 * k, as: Int16.self) }
                }
                let me = try make((aw / 16) * (ah / 16) * 2 * Int(GP_ME_KEEP) * 2)
                image.meBest = AV1MetalEncoder.address(me)
                meBest = me
                image.meSb = AV1MetalEncoder.address(try make(sbCols * sbRows * 4))
                if let seeding = encoder.motionSeed {
                    let out = try make((aw / 16) * (ah / 16) * 8)
                    image.meSeedOut = AV1MetalEncoder.address(out)
                    let gateShare = effectiveInterGateOverShare
                    let mostlyNew = skip.map { m in
                        applyNewPictureAlways || Double(m.count(where: { $0 == 0 })) > gateShare * Double(max(1, m.count))
                    } ?? false
                    if let prev = encoder.lastMotionSeed, prev.buffer.length == out.length,
                       !seeding.runsOnly || (mostlyNew && prev.newPicture) {
                        made.append(prev.buffer)
                        image.meSeedIn = AV1MetalEncoder.address(prev.buffer)
                        image.meZeroR = Int32(seeding.zeroRadius)
                        image.meSeedR = Int32(seeding.seedRadius)
                        image.meSeedFlags = (seeding.zeroSeeds ? 1 : 0) | (seeding.inGate ? 2 : 0)
                        seedsMotion = true
                    }
                    encoder.lastMotionSeed = (out, mostlyNew)
                } else {
                    encoder.lastMotionSeed = nil
                }
                let tables = try encoder.interTables(superblocks: sbCols * sbRows)
                made += [tables.candidates, tables.sad]
                image.meU = AV1MetalEncoder.address(tables.candidates)
                image.meSad = AV1MetalEncoder.address(tables.sad)
            } else {
                meBest = nil
                encoder.lastMotionSeed = nil
            }
            shOff.withUnsafeBytes { src in withUnsafeMutableBytes(of: &image.shOff) { $0.copyMemory(from: src) } }
            nbx.withUnsafeBytes { src in withUnsafeMutableBytes(of: &image.shNbx) { $0.copyMemory(from: src) } }
            nby.withUnsafeBytes { src in withUnsafeMutableBytes(of: &image.shNby) { $0.copyMemory(from: src) } }

            let nSb = sbCols * sbRows
            let imageBuffer = try make(MemoryLayout<GpImage>.stride)
            imageBuffer.contents().storeBytes(of: image, as: GpImage.self)
            // (luma's matrix: none without matrices or at level 15)
            imageIsFixed = image.edgeFilter == 0 && (image.usingQm == 0 || image.qm.0 >= 15)
            // the analysis's results: the previous picture's, kept where its source is unchanged
            let cache = try encoder.analysisCache(width: width, height: height, qindex: qindex, shapeMask: shapeMask, blocks: Int(blkTotal),
                                                  superblocks: sbCols * sbRows, newPicture: newPictureAnalysis, chroma444: chroma444,
                                                  tenBit: tenBit)
            func keep(_ b: any MTLBuffer) -> any MTLBuffer { made.append(b); return b }
            let blk = try cache.map { keep($0.blockResults) } ?? make(Int(blkTotal) * MemoryLayout<GpBlockRes>.stride)
            blockResults = blk
            shapeOffset = shOff
            shapeColumns = nbx
            let starts = try make(Int(GP_NSHAPES) * 2 * 4)   // per shape: [first block of image 0, total]
            for s in 0..<Int(GP_NSHAPES) {
                starts.contents().storeBytes(of: shTotal[s], toByteOffset: s * 8 + 4, as: UInt32.self)
            }
            let sbImg = try make(nSb * 4)
            leaves = try cache.map { keep($0.leaves) } ?? make(nSb * Int(GP_MAX_LEAVES) * MemoryLayout<GpLeaf>.stride)
            leafCount = try cache.map { keep($0.leafCount) } ?? make(nSb * 2)
            leafDecisions = try cache.map { keep($0.leafDecisions) }
                ?? make(nSb * Int(GP_MAX_LEAVES) * MemoryLayout<GpLeafDecision>.stride)
            interResults = try cache.map { keep($0.interResults) } ?? make(meBest != nil ? Int(blkTotal) * MemoryLayout<GpInterRes>.stride : 16)
            decidesLeaves = encoder.decidesLeaves
            leafOffsets = try make(4 * (nSb + 1))
            leafDispatch = try make(2 * MemoryLayout<MTLDispatchThreadgroupsIndirectArguments>.stride)
            leafRest = try make(4 * nSb * Int(GP_MAX_LEAVES))
            let sbJ = try cache.map { keep($0.sbJ) } ?? make(nSb * 4)
            var sbKeep: (any MTLBuffer)?, sbList: (any MTLBuffer)?
            if let cache {
                cache.markUnchanged(y: yRaw, u: uRaw, v: vRaw, width: width, height: height, chroma444: chroma444,
                                    sampleBytes: tenBit ? 2 : 1,
                                    sbCols: (miCols + 15) >> 4, sbRows: (miRows + 15) >> 4,
                                    skip: skip?.count == ((miCols + 15) >> 4) * ((miRows + 15) >> 4) ? skip : nil,
                                    sbQindex: sbQindex)
                sbKeep = keep(cache.keep)
                sbList = keep(cache.stale)
            }
            staleSuperblocks = cache?.staleCount
            choiceSuperblocks = cache?.firstWithSkip == true ? sbCols * sbRows : cache?.staleCount
            // a partition with GPU work (`execute`'s) is read from its readout; one without, from the
            // analysis's buffers, which the next analysis then mustn't overwrite before it's read
            let readsLive = !closedLoop && !encoder.profilesStages && staleSuperblocks == 0
            readout = closedLoop || readsLive ? nil : try encoder.readout(Int(seq & 1), superblocks: nSb)
            waitsForRead = encoder.lastReadsLive ? seq - 1 : seq >= 2 ? seq - 2 : 0
            encoder.lastReadsLive = readsLive
            keptSuperblocks = cache?.keptCount ?? 0
            cacheRef = cache
            keptFlags = sbKeep
            encoder.referenceSource = src
            encoder.referenceSourceOwner = (!tenBit && externalSource) ? sourceOwner : nil
            encoder.lastKeptSuperblocks = keptSuperblocks
            let out = closedLoop ? nSb : 0
            sbOut = try make(out * MemoryLayout<GpSbOut>.stride)
            oBlocks = try make(out * Int(GP_MAX_LEAVES) * MemoryLayout<av1g_block>.stride)
            oBlockTxb = try make(out * Int(GP_MAX_LEAVES) * 2)
            oTxb = try make(out * Int(GP_MAX_TXB) * MemoryLayout<av1g_txb>.stride)
            oCoeffs = try make(out * Int(GP_SB_COEFFS) * 2)
            let stats = try make(16 * 4)

            // wavefront per tile: step = column + 2 * row from the tile's origin
            for tr in 0..<Int(tl.rows) {
                for tc in 0..<Int(tl.cols) {
                    let r0 = Int(rowStarts[tr]) >> 4, r1 = (Int(rowStarts[tr + 1]) + 15) >> 4
                    let c0 = Int(colStarts[tc]) >> 4, c1 = (Int(colStarts[tc + 1]) + 15) >> 4
                    for r in r0..<r1 {
                        for c in c0..<c1 {
                            let s = (c - c0) + 2 * (r - r0)
                            while steps.count <= s { steps.append([]) }
                            steps[s].append(UInt32(r * sbCols + c))
                        }
                    }
                }
            }
            let widest = steps.map(\.count).max() ?? 1
            let scratch = try make(closedLoop ? widest * AV1MetalEncoder.reconScratchBytes : 16)

            batch.nimg = 1
            batch.img = AV1MetalEncoder.address(imageBuffer)
            batch.blk = AV1MetalEncoder.address(blk)
            batch.shImgStart = AV1MetalEncoder.address(starts)
            batch.nSb = UInt32(nSb)
            batch.sbImg = AV1MetalEncoder.address(sbImg)
            batch.leaves = AV1MetalEncoder.address(leaves)
            batch.leafCountW = AV1MetalEncoder.address(leafCount)
            batch.sbJ = AV1MetalEncoder.address(sbJ)
            batch.sbOut = AV1MetalEncoder.address(sbOut)
            batch.oBlocks = AV1MetalEncoder.address(oBlocks)
            batch.oBlockTxb = AV1MetalEncoder.address(oBlockTxb)
            batch.oTxb = AV1MetalEncoder.address(oTxb)
            batch.oCoeffs = AV1MetalEncoder.address(oCoeffs)
            batch.stats = AV1MetalEncoder.address(stats)
            batch.bigScratch = UnsafeMutableRawPointer(bitPattern: UInt(scratch.gpuAddress))
            batch.leafDec = AV1MetalEncoder.address(leafDecisions)
            batch.sbKeep = sbKeep.flatMap { AV1MetalEncoder.address($0) }
            batch.sbList = sbList.flatMap { AV1MetalEncoder.address($0) }
            batch.nSbList = UInt32(staleSuperblocks ?? 0)
            batch.inter = meBest != nil ? AV1MetalEncoder.address(interResults) : nil
            if let counts = mlCounts {
                let list = try kept(4, Int(max(blkTotal, 1)) * 4)
                mlListBuffer = list
                batch.mlList = AV1MetalEncoder.address(list)
                batch.mlCount = AV1MetalEncoder.address(counts)
            }
            if encoder.dumpsTrainingData {
                let debug = try make(sbCols * sbRows * Int(GP_DP_DEBUG) * 4)
                nodeCostBuffer = debug
                batch.dpDebug = AV1MetalEncoder.address(debug)
            }
            tiles = tl
            buffers = made
        }

        // (a run whose results are never read mustn't hold up the next picture's)
        deinit { encoder.markRead(seq) }

        /// Whether the analysis runs at the settings its fixed kernels are compiled for (k_analysis.h's
        /// `ga_fixed`): one candidate (K and kLarge), no tx-type search, no intra edge filter, no luma
        /// quantizer matrix, no external screener.
        func analysisIsFixed(_ p: GpParams) -> Bool {
            let external = withUnsafeBytes(of: batch.extCand) { $0.contains { $0 != 0 } }
            return imageIsFixed && !external && p.K == 1 && p.kLarge <= 1 && p.txSearch == 0
        }

        /// Encodes the stages. With `wait` false (and no profiling), returns the
        /// committed command buffer instead of waiting for it.
        @discardableResult
        func execute(closedLoop: Bool, wait: Bool = true) throws -> (any MTLCommandBuffer)? {
            let profiling = encoder.profilesStages
            var stages = StageTimes()
            stages.wavefrontSteps = closedLoop ? steps.count : 0
            var commands: (any MTLCommandBuffer)?
            var compute: (any MTLComputeCommandEncoder)?
            var params = isInter && encoder.interPreset != nil ? AV1MetalEncoder.params(for: encoder.interPreset!) : encoder.params
            if let preset = newPictureAnalysis?.preset { params = AV1MetalEncoder.params(for: preset) }
            params.leafDecide = decidesLeaves ? 1 : 0
            params.pruneVar = mlMask != nil ? 0 : encoder.busyBlockPrune
            // the share of the picture coded (not copied): the same with kept analysis as without
            let codedShare = skipped.map { m in Double(m.count(where: { $0 == 0 })) / Double(max(1, m.count)) } ?? 1
            if !encoder.searchesAngleDeltas || codedShare > effectiveAngleDeltasUpToShare { params.deltas = 0; params.uvDeltas = 0 }
            params.shapeMask = resolvedShapeMask
            // the inter gate where most of the picture is new (a switch of Spaces, apps or windows)
            params.interGate = (applyNewPictureAlways || codedShare > effectiveInterGateOverShare) ? encoder.interGate : 0
            params.leafTxSearch = Int32(encoder.leafTxSearchPixels)
            params.leafChromaAngled = encoder.leafChromaAngledModes ? 1 : 0
            params.meSubpel = newPictureAnalysis?.subpel ?? encoder.searchesSubpelMotion ? 1 : 0
            params.interSkipsIntra = encoder.interSkipsIntra ? 1 : 0
            // An inter frame's motion search and inter candidates in a command buffer of their own,
            // ahead of the gate (`splitsMotion`): the rest, behind it, in a second.
            let splits = encoder.splitsMotion && isInter && !profiling && !closedLoop && gateValue > 0
                && (staleSuperblocks ?? (sbCols * sbRows)) > 0
            var gated = !splits
            func open() throws -> any MTLComputeCommandEncoder {
                if let compute { return compute }
                guard var c = encoder.queue.makeCommandBuffer() else { throw Failure.metal("no command buffer") }
                // the earlier pictures' results this one's overwrite are read (`waitsForRead`)
                if waitsForRead > 0 { c.encodeWaitForEvent(encoder.readEvent, value: waitsForRead) }
                // and whatever the caller orders it behind (`beginPartition(after:)`)
                if gateValue > 0, gated { c.encodeWaitForEvent(encoder.gate, value: gateValue) }
                // a recycled cache's buffers, zero as new ones are, before this analysis writes
                // them and after the analyses and reads before it (the waits above, and the
                // queue's order: the buffers are tracked)
                // (taken here, not as the run is set up, so that a run that fails before its GPU
                // work leaves them to the next)
                if let clears = cacheRef?.takeClears(), !clears.isEmpty {
                    guard let blit = c.makeBlitCommandEncoder() else { throw Failure.metal("no blit encoder") }
                    for (b, length) in clears where length > 0 { blit.fill(buffer: b, range: 0..<length, value: 0) }
                    blit.endEncoding()
                    if profiling {  // (on its own, so that no stage's time holds it)
                        c.commit()
                        c.waitUntilCompleted()
                        guard let next = encoder.queue.makeCommandBuffer() else { throw Failure.metal("no command buffer") }
                        c = next
                    }
                }
                guard let e = c.makeComputeCommandEncoder(dispatchType: .concurrent) else { throw Failure.metal("no command encoder") }
                c.label = "AV1 analysis"  // for Instruments
                for b in buffers { e.useResource(b, usage: [.read, .write]) }
                e.setBytes(&batch, length: MemoryLayout<GpBatch>.stride, index: 0)
                e.setBytes(&params, length: MemoryLayout<GpParams>.stride, index: 1)
                commands = c
                compute = e
                return e
            }
            /// Ends a stage: when profiling, commits it and returns its GPU time.
            func close() throws -> Double {
                guard let c = commands, let e = compute else { return 0 }
                e.endEncoding()
                c.commit()
                c.waitUntilCompleted()
                if let error = c.error { throw Failure.metal("\(error)") }
                commands = nil
                compute = nil
                return c.gpuEndTime - c.gpuStartTime
            }
            func encodeProxy8(_ e: any MTLComputeCommandEncoder) {
                let nY = UInt32((aw * ah) / 4)
                let nUV = UInt32(((aw / 2) * (ah / 2)) / 4)
                var counts = SIMD2<UInt32>(nY, nUV)
                e.setComputePipelineState(encoder.proxy8)
                for k in 0..<3 {
                    e.setBuffer(source16[k], offset: 0, index: 2 + k)
                    e.setBuffer(source[k], offset: 0, index: 5 + k)
                }
                e.setBytes(&counts, length: MemoryLayout.size(ofValue: counts), index: 8)
                e.dispatchThreads(MTLSize(width: Int(nY + 2 * nUV), height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            // every SB keeps the previous picture's analysis, and its results are in the cache
            if !closedLoop, !profiling, staleSuperblocks == 0 {
                if tenBit {
                    // Still populate the 8-bit proxy so `referenceSource[0]` stays current for the
                    // next inter frame's GPU motion search.
                    guard let c = encoder.queue.makeCommandBuffer(),
                          let e = c.makeComputeCommandEncoder() else { throw Failure.metal("no command encoder") }
                    c.label = "AV1 proxy8"
                    encodeProxy8(e)
                    e.endEncoding()
                    c.commit()
                    if !wait { return c }
                    c.waitUntilCompleted()
                    if let error = c.error { throw Failure.metal("\(error)") }
                    encoder.lastGPUSeconds = c.gpuEndTime - c.gpuStartTime
                    return nil
                }
                if wait { encoder.lastGPUSeconds = 0 }
                return nil
            }
            let kernels = try encoder.analysisKernels(fixed: analysisIsFixed(params))  // (compiled the first time)
            let t0 = CACurrentMediaTime()
            var e = try open()
            if tenBit {  // 10-bit source -> 8-bit analysis proxy before any motion search or analysis reads it
                encodeProxy8(e)
                e.memoryBarrier(scope: .buffers)
            }
            if chroma444 {  // the analysis's chroma, from the full-size planes, before anything reads it
                var dims = SIMD4<UInt32>(UInt32(aw), UInt32(ah), UInt32(width), UInt32(height))
                e.setComputePipelineState(encoder.chroma420)
                for k in 0..<4 { e.setBuffer(source[[3, 4, 1, 2][k]], offset: 0, index: 2 + k) }
                e.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 6)
                e.dispatchThreads(MTLSize(width: aw / 2, height: ah / 2, depth: 2), threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1))
                e.memoryBarrier(scope: .buffers)
            }
            // the shapes the thread-per-block kernel takes (the analysis loop below decides the same):
            // in an inter frame, not those of 64 samples and up (below), but those up to 128 (8x8, 8x16,
            // 16x8) where most of the picture is new, which few blocks skip the intra search of (5K:
            // 8x8 3.2 -> 2.0 ms; photos' 8x16 and 16x8 5.3 -> 3.6)
            let newPicture = isInter && (applyNewPictureAlways || codedShare > effectiveInterGateOverShare)
            func takesSIMDGroup(_ size: (w: Int, h: Int), _ n: Int) -> Bool {
                isInter && (n < 4096 || (size.w * size.h >= 64 && !(newPicture && size.w * size.h <= 128)))
            }
            func smallKernel(_ s: Int) -> Bool {
                guard shTotal[s] > 0, params.smallKernel != 0, kernels.small[s] != nil else { return false }
                let size = AV1MetalEncoder.blockSizes[s]
                let n = staleSuperblocks.map { $0 * (64 / size.w) * (64 / size.h) } ?? Int(shTotal[s])
                let chosen = choiceSuperblocks.map { $0 * (64 / size.w) * (64 / size.h) } ?? Int(shTotal[s])
                return n > 0 && !takesSIMDGroup(size, chosen)
            }
            let analyzed = staleSuperblocks ?? (sbCols * sbRows)
            if isInter, analyzed > 0 {  // long-range motion per SB, then per 16x16, alongside the analysis
                // the previous picture's strips summed once, where enough SBs search that neighbours'
                // ranges overlap (a search reads ~20 SBs' strips; the same sums either way)
                let table = (choiceSuperblocks ?? analyzed) * AV1MetalEncoder.projectionTableShare >= sbCols * sbRows
                    ? try encoder.projectionTable(superblocks: sbCols * sbRows) : nil
                if let table {
                    e.setComputePipelineState(encoder.projectionSums)
                    e.setBuffer(table, offset: 0, index: 3)
                    e.dispatchThreadgroups(MTLSize(width: sbCols * sbRows, height: 1, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    e.memoryBarrier(scope: .buffers)
                }
                var sbs = UInt32(analyzed), useTable: UInt32 = table != nil ? 1 : 0
                e.setComputePipelineState(encoder.projectionSearch)
                e.setBytes(&sbs, length: 4, index: 2)
                if let table { e.setBuffer(table, offset: 0, index: 3) } else { e.setBytes(&useTable, length: 4, index: 3) }
                e.setBytes(&useTable, length: 4, index: 4)
                e.dispatchThreadgroups(MTLSize(width: analyzed, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
                var cells = UInt32(analyzed * 16)
                e.setComputePipelineState(try encoder.motionSearch(seeded: seedsMotion))
                e.setBytes(&cells, length: 4, index: 2)
                e.dispatchThreadgroups(MTLSize(width: (Int(cells) + 3) / 4, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
                e.setComputePipelineState(encoder.candidateSAD)  // the SB's candidates, its 8x8s' SADs
                e.dispatchThreadgroups(MTLSize(width: analyzed, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                if profiling {
                    stages.motionSearch = try close()
                    e = try open()
                }
            }
            if isInter, analyzed > 0 {  // the inter candidates, which the intra analysis then weighs
                e.memoryBarrier(scope: .buffers)
                for s in 0..<Int(GP_NSHAPES) where shTotal[s] > 0 {
                    guard let (pipeline, blocks, threads) = encoder.inter[s] else { continue }
                    let size = AV1MetalEncoder.blockSizes[s]
                    var n = staleSuperblocks != nil ? UInt32(analyzed * (64 / size.w) * (64 / size.h)) : shTotal[s]
                    e.setComputePipelineState(pipeline)
                    e.setBytes(&n, length: 4, index: 2)
                    e.setBuffer(encoder.forwardMatrices, offset: 0, index: 3)
                    e.dispatchThreadgroups(MTLSize(width: (Int(n) + blocks - 1) / blocks, height: 1, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
                }
                if profiling {
                    stages.interSearch = try close()
                    e = try open()
                }
            }
            if splits, let c = commands {  // the motion search's command buffer, committed; the rest behind the gate
                e.endEncoding()
                c.label = "AV1 analysis (motion)"
                c.commit()
                AV1HybridEncoder.trace("analysis motion commit seq \(seq)")
                motionCommands = c
                commands = nil
                compute = nil
                gated = true
                e = try open()
            }
            if isInter, analyzed > 0 { e.memoryBarrier(scope: .buffers) }
            if let mask = mlMask, let weights = encoder.mlWeights, let lp = encoder.learnedPrune,
               let stats = mlStatsBuffer, let keepBuffer = mlKeep, let counts = mlCounts {
                // learned pruning: node statistics, the cells' network, each SB's skip flags (repaired),
                // then the small shapes' lists (k_ml.h); after an inter frame's motion search and inter
                // candidates, whose results the lists read
                func threads(_ n: Int) -> (MTLSize, MTLSize) { (MTLSize(width: max(n, 1), height: 1, depth: 1), MTLSize(width: 64, height: 1, depth: 1)) }
                // with kept analysis, the passes cover the stale list's SBs only (B.sbList): `per`
                // items an SB, or the whole picture's `all`
                let stale = staleSuperblocks
                func items(_ per: Int, all: Int) -> Int { stale.map { $0 * per } ?? all }
                e.setComputePipelineState(encoder.mlStats)
                e.setBuffer(stats, offset: 0, index: 3)
                e.setBytes(mlBases, length: 16, index: 4)
                e.dispatchThreadgroups(MTLSize(width: max(1, items(1, all: sbCols * sbRows)), height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
                if let modes = mlModes, let modeWeights = encoder.mlModeWeights {
                    // each whole node's modes, beside the cells' network
                    var modeEps = newPictureAnalysis?.modeEps ?? lp.modeEps
                    e.setComputePipelineState(encoder.mlMode)
                    e.setBuffer(stats, offset: 0, index: 3)
                    e.setBuffer(modeWeights, offset: 0, index: 5)
                    e.setBytes(&modeEps, length: 4, index: 7)
                    e.setBuffer(modes, offset: 0, index: 10)
                    for level in 0..<4 {
                        var lv = UInt32(level), base = mlBases[level]
                        let n = 8 << level
                        e.setBytes(&lv, length: 4, index: 2)
                        e.setBytes(&base, length: 4, index: 4)
                        let (g, t) = threads(items((8 >> level) * (8 >> level), all: (width / n) * (height / n)))
                        e.dispatchThreads(g, threadsPerThreadgroup: t)
                    }
                }
                var eps = newPictureAnalysis?.eps ?? lp.eps
                e.setComputePipelineState(encoder.mlCell)
                e.setBytes(mlBases, length: 16, index: 4)
                e.setBuffer(weights, offset: 0, index: 5)
                e.setBuffer(keepBuffer, offset: 0, index: 6)
                e.setBytes(&eps, length: 4, index: 7)
                e.setBuffer(counts, offset: 0, index: 8)
                let (gc, tc) = threads(max(items(64, all: aw / 8 * (ah / 8)), Int(GP_NSHAPES)))
                e.dispatchThreads(gc, threadsPerThreadgroup: tc)
                e.memoryBarrier(scope: .buffers)
                e.setComputePipelineState(encoder.mlTree)
                e.setBuffer(mask, offset: 0, index: 9)
                let (gt, tt) = threads(items(1, all: sbCols * sbRows))
                e.dispatchThreads(gt, threadsPerThreadgroup: tt)
                e.memoryBarrier(scope: .buffers)
                e.setComputePipelineState(encoder.mlList)
                for s in 0..<Int(GP_NSHAPES) where mlListBuffer != nil && smallKernel(s) {
                    var bs = UInt32(s)
                    e.setBytes(&bs, length: 4, index: 2)
                    let size = AV1MetalEncoder.blockSizes[s]
                    let (g, t) = threads(items((64 / size.w) * (64 / size.h), all: Int(shTotal[s])))
                    e.dispatchThreads(g, threadsPerThreadgroup: t)
                }
                e.memoryBarrier(scope: .buffers)
                if profiling { stages.mlPrune = try close(); e = try open() }
            }
            for s in 0..<Int(GP_NSHAPES) where shTotal[s] > 0 {
                var n = shTotal[s]
                if let stale = staleSuperblocks {  // only the listed SBs' blocks
                    let size = AV1MetalEncoder.blockSizes[s]
                    n = UInt32(stale * (64 / size.w) * (64 / size.h))
                    if n == 0 { continue }
                }
                // the thread-per-block kernel has the throughput, but one block's chain of work on
                // one thread takes ~1.5 ms: an inter frame analyzing little takes the SIMD-group one
                // (whose float sums may order differently: kept analysis of a key frame stays the
                // thread kernel, and so the same as fresh analysis). An inter frame's blocks of 64
                // samples and up take it too: where inter prediction leaves nothing to code, a block
                // skips the intra search, and a thread-per-block SIMD-group then waits on its
                // slowest block (8x8 to 16x8 3-6x slower there; BENCHMARKS)
                let size = AV1MetalEncoder.blockSizes[s]
                let fewBlocks = takesSIMDGroup(size, choiceSuperblocks.map { $0 * (64 / size.w) * (64 / size.h) } ?? Int(n))
                if params.smallKernel != 0, !fewBlocks, let pipeline = kernels.small[s] {
                    if mlListBuffer != nil { n = shTotal[s] }  // the list's count bounds it
                    e.setComputePipelineState(pipeline)
                    e.setBytes(&n, length: 4, index: 2)
                    e.dispatchThreads(MTLSize(width: Int(n), height: 1, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: AV1MetalEncoder.smallThreads, height: 1, depth: 1))
                    if profiling {
                        let t = try close()
                        stages.shapes[s] = t
                        stages.analysis += t
                        e = try open()
                    }
                    continue
                }
                guard let (pipeline, warps, threads) = kernels.simd[s] else { continue }
                e.setComputePipelineState(pipeline)
                e.setBytes(&n, length: 4, index: 2)
                e.setBuffer(encoder.forwardMatrices, offset: 0, index: 3)
                e.dispatchThreadgroups(MTLSize(width: (Int(n) + warps - 1) / warps, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
                if profiling {
                    let t = try close()
                    stages.shapes[s] = t
                    stages.analysis += t
                    e = try open()
                }
            }
            if profiling { stages.analysis += try close() }
            e = try open()
            e.memoryBarrier(scope: .buffers)
            let nSb = sbCols * sbRows
            let dpThreads = staleSuperblocks ?? nSb
            if dpThreads > 0 {
                e.setComputePipelineState(encoder.dp)  // a SIMD-group per SB, 4 to a threadgroup
                e.dispatchThreadgroups(MTLSize(width: (dpThreads + 3) / 4, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            if decidesLeaves {
                if profiling { stages.partition = try close(); e = try open() }
                e.memoryBarrier(scope: .buffers)
                e.setComputePipelineState(encoder.leafScan)
                e.setBuffer(leafOffsets, offset: 0, index: 2)
                e.setBuffer(leafDispatch, offset: 0, index: 3)
                e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
                e.setComputePipelineState(encoder.leafSmall)  // a leaf a thread; it lists the rest
                e.setBuffer(leafRest, offset: 0, index: 4)
                e.setBuffer(encoder.leafRates, offset: 0, index: 5)
                e.dispatchThreadgroups(indirectBuffer: leafDispatch, indirectBufferOffset: 0,
                                       threadsPerThreadgroup: MTLSize(width: AV1MetalEncoder.leafSmallThreads, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
                e.setComputePipelineState(encoder.leaf)  // a SIMD-group per leaf of the rest
                e.dispatchThreadgroups(indirectBuffer: leafDispatch,
                                       indirectBufferOffset: MemoryLayout<MTLDispatchThreadgroupsIndirectArguments>.stride,
                                       threadsPerThreadgroup: MTLSize(width: AV1MetalEncoder.leafThreads, height: 1, depth: 1))
            }
            if profiling {
                let t = try close()
                if decidesLeaves { stages.leaves = t } else { stages.partition = t }
            }
            if let readout {  // the partition as the CPU reads it, apart from what the next analysis overwrites
                if profiling { e = try open() }
                e.memoryBarrier(scope: .buffers)
                e.setComputePipelineState(encoder.leafOut)
                e.setBuffer(readout.blocks, offset: 0, index: 2)
                e.setBuffer(readout.types, offset: 0, index: 3)
                e.setBuffer(readout.inter, offset: 0, index: 4)
                e.setBuffer(readout.counts, offset: 0, index: 5)
                var flags: UInt32 = (isInter ? 1 : 0) | (decidesLeaves ? 2 : 0)
                e.setBytes(&flags, length: 4, index: 6)
                e.dispatchThreads(MTLSize(width: Int(GP_MAX_LEAVES), height: nSb, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                if profiling { _ = try close() }
            }
            if closedLoop {
                e = try open()
                e.setComputePipelineState(try encoder.reconPipeline())
                for step in steps {
                    e.memoryBarrier(scope: .buffers)
                    e.setBytes(step, length: step.count * 4, index: 2)
                    e.dispatchThreadgroups(MTLSize(width: step.count, height: 1, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: AV1MetalEncoder.reconThreads, height: 1, depth: 1))
                }
                stages.closedLoop = profiling ? try close() : 0
            }
            if let c = commands, let e = compute {
                e.endEncoding()
                c.commit()
                AV1HybridEncoder.trace("analysis commit seq \(seq) gate \(gateValue) read \(waitsForRead)")
                if !wait { return c }
                c.waitUntilCompleted()
                if let error = c.error { throw Failure.metal("\(error)") }
                encoder.lastGPUSeconds = c.gpuEndTime - c.gpuStartTime
            } else {
                encoder.lastGPUSeconds = stages.analysis + stages.partition + stages.leaves + stages.closedLoop
            }
            stages.wall = CACurrentMediaTime() - t0
            encoder.lastStages = stages
            return nil
        }

        /// Superblocks in decode order: tiles in raster order, superblocks in raster order inside each.
        func decodeOrder() -> [Int] {
            let colStarts = withUnsafeBytes(of: tiles.mi_col_starts) { Array($0.bindMemory(to: UInt32.self)) }
            let rowStarts = withUnsafeBytes(of: tiles.mi_row_starts) { Array($0.bindMemory(to: UInt32.self)) }
            var order: [Int] = []
            for tr in 0..<Int(tiles.rows) {
                for tc in 0..<Int(tiles.cols) {
                    for r in stride(from: Int(rowStarts[tr]), to: Int(rowStarts[tr + 1]), by: 16) {
                        for c in stride(from: Int(colStarts[tc]), to: Int(colStarts[tc + 1]), by: 16) {
                            order.append((r >> 4) * sbCols + (c >> 4))
                        }
                    }
                }
            }
            return order
        }

        /// The partition's blocks, luma tx types and (an inter frame's) motion, in decode order. It
        /// is on the critical path (the closed loop waits for it): two passes, counting then
        /// writing in place, and the cache keeps the arrays it returns rather than copies.
        func leafBlocks() -> ([av1g_block], [UInt8], [av1g_block_inter]) {
            let interRes = interResults.contents().assumingMemoryBound(to: GpInterRes.self)
            let leafPtr = leaves.contents().assumingMemoryBound(to: GpLeaf.self)
            let results = blockResults.contents().assumingMemoryBound(to: GpBlockRes.self)
            let decisions = leafDecisions.contents().assumingMemoryBound(to: GpLeafDecision.self)
            // (k_leaf_out's copy of them when the analysis ran on the GPU)
            let counts = (readout?.counts ?? leafCount).contents().assumingMemoryBound(to: UInt16.self)
            let out = readout.map { r in
                (blocks: UnsafePointer(r.blocks.contents().assumingMemoryBound(to: av1g_block.self)),
                 types: UnsafePointer(r.types.contents().assumingMemoryBound(to: UInt8.self)),
                 inter: UnsafePointer(r.inter.contents().assumingMemoryBound(to: av1g_block_inter.self)))
            }
            // SBs whose analysis was kept have the blocks of the last picture that analyzed them
            let cache = cacheRef
            let kept = keptFlags?.contents().assumingMemoryBound(to: UInt8.self)
            defer { encoder.markRead(seq) }
            let nSb = sbCols * sbRows
            if let cache, cache.entries.count != nSb {
                cache.entries = Array(repeating: AnalysisCache.Entry(), count: nSb)
                cache.generations = []
                cache.users = []
            }
            let skips = skipped.flatMap { $0.count == nSb ? $0 : nil }
            let order = decodeOrder()
            // each SB's blocks: 0 skipped (one block stands for it), 1 kept (the cache's), 2 its leaves
            var how = [UInt8](repeating: 2, count: nSb)
            var total = 0, analyzed = 0
            for sb in order {
                if let skips, skips[sb] != 0 {
                    how[sb] = 0
                    total += 1
                } else if let cache, let kept, kept[sb] != 0, cache.entries[sb].count > 0 {
                    how[sb] = 1
                    total += Int(cache.entries[sb].count)
                } else {
                    total += Int(counts[sb])
                    analyzed += 1
                }
            }
            let inter = isInter, leafDecide = decidesLeaves
            let sizes = AV1MetalEncoder.blockSizes
            let offsets = shapeOffset, columns = shapeColumns
            let maxLeaves = Int(GP_MAX_LEAVES)
            var blocks = [av1g_block](repeating: av1g_block(), count: total)
            var types = [UInt8](repeating: 0, count: total)
            var motion = [av1g_block_inter](repeating: av1g_block_inter(), count: inter ? total : 0)
            // the slot this partition's arrays take in the cache, if any SB is analyzed
            var generation = -1
            if let cache, analyzed > 0 {
                generation = cache.users.firstIndex(of: 0) ?? cache.users.count
                if generation == cache.users.count {
                    cache.users.append(0)
                    cache.generations.append(([], [], []))
                }
            }
            blocks.withUnsafeMutableBufferPointer { bp in
                types.withUnsafeMutableBufferPointer { tp in
                    motion.withUnsafeMutableBufferPointer { ip in
                        var n = 0
                        for sb in order {
                            switch how[sb] {
                            case 0:  // the caller replaces it: one block at its origin stands for it
                                var b = av1g_block()
                                (b.mi_row, b.mi_col, b.bsize) = (UInt16((sb / sbCols) * 16), UInt16((sb % sbCols) * 16),
                                                                 UInt8(AV1G_BLOCK_64X64))
                                bp[n] = b
                                n += 1
                            case 1:
                                let e = cache!.entries[sb]
                                let g = Int(e.generation), at = Int(e.start), count = Int(e.count)
                                cache!.generations[g].blocks.withUnsafeBufferPointer { (bp.baseAddress! + n).update(from: $0.baseAddress! + at, count: count) }
                                cache!.generations[g].types.withUnsafeBufferPointer { (tp.baseAddress! + n).update(from: $0.baseAddress! + at, count: count) }
                                // (an intra picture's blocks have no motion: none, in an inter frame)
                                if inter, !cache!.generations[g].inter.isEmpty {
                                    cache!.generations[g].inter.withUnsafeBufferPointer { (ip.baseAddress! + n).update(from: $0.baseAddress! + at, count: count) }
                                }
                                n += count
                            default:
                                let first = n
                                if let out {  // k_leaf_out's: the same blocks, made on the GPU
                                    let count = Int(counts[sb]), at = sb * maxLeaves
                                    if count > 0 {
                                        (bp.baseAddress! + n).update(from: out.blocks + at, count: count)
                                        (tp.baseAddress! + n).update(from: out.types + at, count: count)
                                        if inter { (ip.baseAddress! + n).update(from: out.inter + at, count: count) }
                                    }
                                    n += count
                                } else {
                                    let r = (sb / sbCols) * 16, c = (sb % sbCols) * 16
                                    for k in 0..<Int(counts[sb]) {
                                        let leaf = leafPtr[sb * maxLeaves + k]
                                        var b = av1g_block()
                                        b.mi_row = UInt16(r + Int(leaf.y4))
                                        b.mi_col = UInt16(c + Int(leaf.x4))
                                        b.bsize = leaf.bsize
                                        // the analysis's best luma mode for this shape at this position
                                        let s = Int(leaf.bsize), size = sizes[s]
                                        let li = Int(offsets[s]) + (Int(b.mi_row) * 4 / size.h) * Int(columns[s]) + Int(b.mi_col) * 4 / size.w
                                        let res = results[li]
                                        var isInterBlock = false
                                        if inter, size.w >= 8, size.h >= 8, interRes[li].isInter != 0 {
                                            let m = interRes[li]
                                            var bi = av1g_block_inter()
                                            bi.is_inter = 1
                                            bi.mv_row = m.dy
                                            bi.mv_col = m.dx
                                            ip[n] = bi
                                            isInterBlock = true
                                        } else if res.ncand > 0 {
                                            let cand = Int(res.cand.0)
                                            b.y_mode = UInt8(cand >> 3)
                                            b.angle_delta_y = Int8((cand & 7) - 3)
                                        }
                                        var lumaTx: UInt8 = res.ncand > 0 ? res.tx : 0
                                        if leafDecide {
                                            let d = decisions[sb * maxLeaves + k]
                                            b.uv_mode = d.uvMode
                                            b.angle_delta_uv = d.angleUV
                                            b.cfl_alpha_u = d.cflU
                                            b.cfl_alpha_v = d.cflV
                                            lumaTx = d.lumaTx
                                        }
                                        bp[n] = b
                                        tp[n] = isInterBlock ? 0 : lumaTx
                                        n += 1
                                    }
                                }
                                if let cache {  // its entry: these arrays, from `first`
                                    let old = Int(cache.entries[sb].generation)
                                    if old >= 0 { cache.users[old] -= 1 }
                                    cache.users[generation] += 1
                                    cache.entries[sb] = AnalysisCache.Entry(generation: Int32(generation), start: Int32(first),
                                                                            count: Int32(n - first))
                                }
                            }
                        }
                    }
                }
            }
            if let cache {
                if generation >= 0 { cache.generations[generation] = (blocks, types, inter ? motion : []) }
                for g in cache.users.indices where cache.users[g] == 0 { cache.generations[g] = ([], [], []) }
            }
            return (blocks, types, motion)
        }

        /// k_pack's work on the CPU: the per-superblock slots into one record, in decode order.
        func encoded() throws -> Encoded {
            defer { encoder.markRead(seq) }
            let out = sbOut.contents().assumingMemoryBound(to: GpSbOut.self)
            let gBlocks = oBlocks.contents().assumingMemoryBound(to: av1g_block.self)
            let gBlockTxb = oBlockTxb.contents().assumingMemoryBound(to: UInt16.self)
            let gTxb = oTxb.contents().assumingMemoryBound(to: av1g_txb.self)
            let gCoeffs = oCoeffs.contents().assumingMemoryBound(to: Int16.self)
            var blocks: [av1g_block] = [], blockTxb: [UInt32] = [], txb: [av1g_txb] = [], coeffs: [Int16] = []
            for sb in decodeOrder() {
                let o = out[sb]
                let txb0 = UInt32(txb.count), coef0 = UInt32(coeffs.count)
                for k in 0..<Int(o.nBlocks) {
                    blocks.append(gBlocks[sb * Int(GP_MAX_LEAVES) + k])
                    blockTxb.append(txb0 + UInt32(gBlockTxb[sb * Int(GP_MAX_LEAVES) + k]))
                }
                for k in 0..<Int(o.nTxb) {
                    var t = gTxb[sb * Int(GP_MAX_TXB) + k]
                    t.coeff_off += coef0
                    txb.append(t)
                }
                coeffs.append(contentsOf: UnsafeBufferPointer(start: gCoeffs + sb * Int(GP_SB_COEFFS), count: Int(o.nCoeffs)))
            }
            blockTxb.append(UInt32(txb.count))
            var fp = av1g_frame_params()
            fp.version = UInt32(AV1G_DECISIONS_VERSION)
            fp.width = UInt32(width)
            fp.height = UInt32(height)
            fp.base_q_idx = UInt8(qindex)
            fp.tx_mode_select = encoder.params.txSizeSearch != 0 ? 1 : 0
            fp.tile_cols_log2 = Int8(encoder.tiling.columnsLog2)
            fp.tile_rows_log2 = Int8(encoder.tiling.rowsLog2)
            fp.enable_filter_intra = UInt8(encoder.params.filterIntra)
            func planes(_ size: (Int) -> (Int, Int)) -> [[UInt8]] {
                (0..<3).map { p in
                    let (w, h) = size(p)
                    let pitch = p == 0 ? aw : aw / 2
                    let base = rec[p].contents().assumingMemoryBound(to: UInt8.self)
                    var plane = [UInt8](repeating: 0, count: w * h)
                    plane.withUnsafeMutableBufferPointer { d in
                        for row in 0..<h { (d.baseAddress! + row * w).update(from: base + row * pitch, count: w) }
                    }
                    return plane
                }
            }
            let reconstruction = planes { $0 == 0 ? (width, height) : ((width + 1) / 2, (height + 1) / 2) }
            let filterInput = planes { $0 == 0 ? (miCols * 4, miRows * 4) : (miCols * 2, miRows * 2) }
            return Encoded(params: fp, blocks: blocks, blockTxb: blockTxb, txb: txb, coeffs: coeffs,
                           reconstruction: reconstruction, filterInput: filterInput)
        }
    }

    static func address<T>(_ buffer: any MTLBuffer) -> UnsafeMutablePointer<T>? {
        UnsafeMutablePointer(bitPattern: UInt(buffer.gpuAddress))
    }

    static func address<T>(_ buffer: any MTLBuffer) -> UnsafePointer<T>? {
        UnsafePointer(bitPattern: UInt(buffer.gpuAddress))
    }
}
