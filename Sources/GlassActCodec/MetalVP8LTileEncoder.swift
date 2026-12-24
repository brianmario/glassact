#if os(macOS)
import Foundation
public import Metal
import os

// DUAL-IMPLEMENTATION SYNC NOTICE:
// `MetalVP8LTileEncoder` + `MetalVP8LShaderSource` are the Apple-silicon GPU counterpart to
// `RustWebP` / `RustWebPEncoder` (`rust/webp/src/vp8l_enc*.rs`) for batched 64x64 `exact = 1`
// VP8L tiles. Both emit standard RFC 9649 `RIFF/WEBP/VP8L` bitstreams (`Opcode.webpl`) decoded
// identically by `RustWebPDecoder` and Apple `ImageIO`. Keep any wire/transform/codec changes
// synchronized across both implementations (see `AGENTS.md` and `docs/DESIGN.md`).

/// Batched Apple-silicon Metal VP8L (`exact = 1`) lossless encoder for 64×64 BGRA tiles.
///
/// Architecture (v2): 3 compute passes in a single `MTLCommandBuffer` (`1 thread per tile`,
/// `0 B` threadgroup memory, zero per-pixel atomics, 3 warp-homogeneous strategy worklists,
/// MSL 3.1 / macOS 14.4+):
/// 1. `k_vp8l_transform`        — load + solid / palette (1/2/4/8-bit) / strategy / predictor / CrossColor + bucket enqueue
/// 2. `k_vp8l_lz77`             — 2-way packed hash + RLE + 2D spatial LZ77 + color cache (bucketed)
/// 3. `k_vp8l_huffman_and_emit` — canonical length-limited Huffman + 64-bit bitstream emit (bucketed)
///
/// All GPU working and output buffers are grow-only and reused across ticks (`INV-7`),
/// and `beginBatch*` / `finish` let `HostEngine` overlap GPU VP8L encoding with CPU
/// `extract` + `LZ4` + `LZBITMAP` + `DELTA` on the same tick.
///
/// Serial-queue confined (`@unchecked Sendable`, §8.8).
public final class MetalVP8LTileEncoder: @unchecked Sendable {
    public static let tileSize = 64
    public static let tileByteCount = 64 * 64 * 4 // 16,384 B

    /// Source pixel layout read by `k_vp8l_transform`.
    public enum PixelInputFormat: UInt32, Sendable {
        /// Standard 8-bit little-endian BGRA (`pixfmt = 1`, `Opcode.webpl`).
        case bgra8 = 0
        /// Packed 10-bit `'l10r'` `RGB10A2` (`pixfmt = 2`, MSB8 plane of `Opcode.webpl10`:
        /// extracts `B8/G8/R8 = c10 >> 2`, `A8 = 0xFC | a2` on the fly in register).
        case rgb10a2 = 1
    }

    /// Layout-matched mirror of MSL `TileDesc` (8 bytes).
    private struct TileDesc {
        var srcOffsetBytes: UInt32
        var srcRowStride: UInt32
    }

    /// Byte stride of MSL `TileMeta` (`static_assert(sizeof(TileMeta) == 1104)`).
    private static let tileMetaStride = 1104

    /// Byte stride of MSL `TileScratch` (`static_assert(sizeof(TileScratch) == 14336)`).
    private static let tileScratchStride = 14336

    /// Process-wide compiled MSL 3.1 pipelines (compiled once on first Apple-silicon use).
    private final class CompiledPipelines: @unchecked Sendable {
        let device: any MTLDevice
        let transformPSO: any MTLComputePipelineState
        let lz77PSO: any MTLComputePipelineState
        let huffmanPSO: any MTLComputePipelineState

        init(device: any MTLDevice) throws {
            self.device = device
            let opts = MTLCompileOptions()
            if #available(macOS 15, *) {
                opts.mathMode = .safe
            } else {
                opts.fastMathEnabled = false
            }
            opts.languageVersion = .version3_1
            let lib = try device.makeLibrary(source: MetalVP8LShaderSource.source, options: opts)
            guard let fTransform = lib.makeFunction(name: "k_vp8l_transform"),
                  let fLZ77 = lib.makeFunction(name: "k_vp8l_lz77"),
                  let fHuffman = lib.makeFunction(name: "k_vp8l_huffman_and_emit")
            else {
                throw NSError(domain: "MetalVP8LTileEncoder", code: 1,
                              userInfo: [NSLocalizedDescriptionKey: "Missing VP8L Metal kernel function"])
            }
            self.transformPSO = try device.makeComputePipelineState(function: fTransform)
            self.lz77PSO = try device.makeComputePipelineState(function: fLZ77)
            self.huffmanPSO = try device.makeComputePipelineState(function: fHuffman)
        }
    }

    private struct PipelineCacheState {
        var attempted = false
        var pipelines: CompiledPipelines?
        var lastError: String?
    }

    private static let pipelineCache = OSAllocatedUnfairLock(initialState: PipelineCacheState())

    /// Whether this Mac has a real Apple-silicon GPU capable of running the MSL 3.1 tile kernels
    /// (excludes Intel Macs and CI hosted-runner paravirtual GPUs).
    public static var hasCapableGPU: Bool {
        guard let device = MTLCreateSystemDefaultDevice() else { return false }
        return device.supportsFamily(.apple7)
            && !device.name.localizedCaseInsensitiveContains("paravirtual")
    }

    /// True on a base `Apple7` GPU (`7/8`-core M1 with `<= 4` Performance CPU cores).
    public static let isBaseApple7GPU: Bool = {
        guard let device = MTLCreateSystemDefaultDevice(),
              device.supportsFamily(.apple7),
              !device.supportsFamily(.apple8),
              !device.name.localizedCaseInsensitiveContains("paravirtual") else {
            return false
        }
        var perfCores: Int32 = 0
        var size = MemoryLayout<Int32>.size
        if sysctlbyname("hw.perflevel0.physicalcpu", &perfCores, &size, nil, 0) == 0, perfCores > 0 {
            return perfCores <= 4
        }
        return ProcessInfo.processInfo.activeProcessorCount <= 8
    }()

    /// Diagnostic error from the last shader compile attempt, if any.
    public static var lastCompileError: String? {
        pipelineCache.withLock { $0.lastError }
    }

    private static func sharedPipelines() -> CompiledPipelines? {
        pipelineCache.withLock { state in
            if state.attempted { return state.pipelines }
            state.attempted = true
            guard hasCapableGPU, let device = MTLCreateSystemDefaultDevice() else { return nil }
            do {
                let p = try CompiledPipelines(device: device)
                state.pipelines = p
                return p
            } catch {
                state.lastError = String(describing: error)
                return nil
            }
        }
    }

    private let pipelines: CompiledPipelines
    private let queue: any MTLCommandQueue

    // Grow-only reusable buffers (`INV-7`).
    private var capacity: Int = 0
    private var descsBuf: (any MTLBuffer)?
    private var stagingInBuf: (any MTLBuffer)?
    private var workPixelsBuf: (any MTLBuffer)?
    private var metasBuf: (any MTLBuffer)?
    private var scratchesBuf: (any MTLBuffer)?
    private var tokensBuf: (any MTLBuffer)?
    private var outBytesBuf: (any MTLBuffer)?
    private var outLensBuf: (any MTLBuffer)?
    private var bucket0Buf: (any MTLBuffer)?
    private var bucket1Buf: (any MTLBuffer)?
    private var bucket2Buf: (any MTLBuffer)?
    private var bucketCntsBuf: (any MTLBuffer)?

    /// An in-flight GPU VP8L batch submitted asynchronously so the caller can overlap CPU work.
    public struct PendingBatch {
        fileprivate let cmdBuf: any MTLCommandBuffer
        public let count: Int
    }

    /// View of completed GPU-encoded VP8L tile payloads (valid until the next `beginBatch*` call).
    public struct BatchResult {
        public let count: Int
        public let outBytes: UnsafeRawBufferPointer
        public let outLens: UnsafeBufferPointer<UInt32>
        public let gpuUS: Double
        public let schedUS: Double

        /// Returns the exact RIFF/WEBP/VP8L slice for tile `index`, or `nil` if incompressible (`len == 0`).
        @inline(__always)
        public func payload(at index: Int) -> UnsafeRawBufferPointer? {
            let len = Int(outLens[index])
            guard len > 0, let base = outBytes.baseAddress else { return nil }
            return UnsafeRawBufferPointer(start: base.advanced(by: index * MetalVP8LTileEncoder.tileByteCount),
                                          count: len)
        }
    }

    /// Hardware pipeline occupancy diagnostics (`maxTotalThreadsPerThreadgroup` per pass).
    public var pipelineMaxThreads: (transform: Int, lz77: Int, huffman: Int) {
        (pipelines.transformPSO.maxTotalThreadsPerThreadgroup,
         pipelines.lz77PSO.maxTotalThreadsPerThreadgroup,
         pipelines.huffmanPSO.maxTotalThreadsPerThreadgroup)
    }

    /// Creates a reusable Metal VP8L tile encoder, preallocating buffers for `initialCapacity`
    /// tiles (`0` = allocate lazily on first batch). Returns `nil` when no capable Apple-silicon
    /// GPU is available or shader compilation fails.
    public init?(initialCapacity: Int = 0) {
        guard let pipelines = Self.sharedPipelines(),
              let queue = pipelines.device.makeCommandQueue()
        else { return nil }
        self.pipelines = pipelines
        self.queue = queue
        if initialCapacity > 0 {
            guard ensureCapacity(initialCapacity) else { return nil }
        }
    }

    /// Preallocates or grows all reusable GPU buffers to hold at least `needed` tiles (`INV-7`).
    @discardableResult
    public func ensureCapacity(_ needed: Int) -> Bool {
        guard needed > capacity else { return true }
        let newCap = max(needed, max(256, capacity * 2))
        let dev = pipelines.device
        guard let dBuf = dev.makeBuffer(length: newCap * MemoryLayout<TileDesc>.stride, options: .storageModeShared),
              let sBuf = dev.makeBuffer(length: newCap * Self.tileByteCount, options: .storageModeShared),
              let wBuf = dev.makeBuffer(length: newCap * Self.tileByteCount, options: .storageModePrivate),
              let mBuf = dev.makeBuffer(length: newCap * Self.tileMetaStride, options: .storageModePrivate),
              let scBuf = dev.makeBuffer(length: newCap * Self.tileScratchStride, options: .storageModePrivate),
              let tBuf = dev.makeBuffer(length: newCap * (Self.tileSize * Self.tileSize * 4), options: .storageModePrivate),
              let oBuf = dev.makeBuffer(length: newCap * Self.tileByteCount, options: .storageModeShared),
              let lBuf = dev.makeBuffer(length: newCap * MemoryLayout<UInt32>.stride, options: .storageModeShared),
              let b0Buf = dev.makeBuffer(length: newCap * MemoryLayout<UInt32>.stride, options: .storageModePrivate),
              let b1Buf = dev.makeBuffer(length: newCap * MemoryLayout<UInt32>.stride, options: .storageModePrivate),
              let b2Buf = dev.makeBuffer(length: newCap * MemoryLayout<UInt32>.stride, options: .storageModePrivate),
              let bcBuf = dev.makeBuffer(length: 16, options: .storageModePrivate)
        else { return false }
        descsBuf = dBuf
        stagingInBuf = sBuf
        workPixelsBuf = wBuf
        metasBuf = mBuf
        scratchesBuf = scBuf
        tokensBuf = tBuf
        outBytesBuf = oBuf
        outLensBuf = lBuf
        bucket0Buf = b0Buf
        bucket1Buf = b1Buf
        bucket2Buf = b2Buf
        bucketCntsBuf = bcBuf
        capacity = newCap
        return true
    }

    /// Submits a batch of `count` tightly-packed 64×64 tiles (`count * 16384` bytes) to the GPU.
    /// Uses zero-copy `makeBuffer(bytesNoCopy:)` when `tiles` is page-aligned; otherwise copies into
    /// the preallocated shared staging buffer.
    public func beginBatchTight(
        tiles: UnsafeRawBufferPointer, count: Int, pixelFormat: PixelInputFormat = .bgra8
    ) -> PendingBatch? {
        guard count > 0, let base = tiles.baseAddress, tiles.count >= count * Self.tileByteCount else {
            return nil
        }
        guard ensureCapacity(count), let descsBuf, let stagingInBuf else { return nil }

        return autoreleasepool {
            let totalBytes = count * Self.tileByteCount
            let inBuffer: any MTLBuffer
            let pageSize = Int(getpagesize())
            let alignedAddr = (Int(bitPattern: base) & (pageSize - 1)) == 0
            let alignedLen = (tiles.count & (pageSize - 1)) == 0
            if alignedAddr && alignedLen,
               let noCopy = pipelines.device.makeBuffer(
                   bytesNoCopy: UnsafeMutableRawPointer(mutating: base),
                   length: tiles.count,
                   options: .storageModeShared,
                   deallocator: nil
               ) {
                inBuffer = noCopy
            } else {
                stagingInBuf.contents().copyMemory(from: base, byteCount: totalBytes)
                inBuffer = stagingInBuf
            }

            let descPtr = descsBuf.contents().bindMemory(to: TileDesc.self, capacity: count)
            for i in 0..<count {
                descPtr[i] = TileDesc(srcOffsetBytes: UInt32(i * Self.tileByteCount), srcRowStride: 256)
            }
            return submit(inBuffer: inBuffer, count: count, pixelFormat: pixelFormat)
        }
    }

    /// Submits a batch of `count` 64×64 tiles referenced by `(x, y)` pixel coordinates inside a
    /// strided `frame` (`BGRA8` or `'l10r'` `RGB10A2`). Uses zero-copy `makeBuffer(bytesNoCopy:)`
    /// when `frame` is page-aligned (live `IOSurface` base pointers on macOS); otherwise extracts
    /// only the requested tiles into the preallocated shared staging buffer.
    public func beginBatchStrided(
        frame: UnsafeRawBufferPointer,
        bytesPerRow: Int,
        tileXY: UnsafeBufferPointer<(x: Int, y: Int)>,
        pixelFormat: PixelInputFormat = .bgra8
    ) -> PendingBatch? {
        let count = tileXY.count
        guard count > 0, let base = frame.baseAddress, bytesPerRow >= Self.tileSize * 4 else { return nil }
        guard ensureCapacity(count), let descsBuf, let stagingInBuf else { return nil }

        return autoreleasepool {
            let descPtr = descsBuf.contents().bindMemory(to: TileDesc.self, capacity: count)
            let pageSize = Int(getpagesize())
            let alignedAddr = (Int(bitPattern: base) & (pageSize - 1)) == 0
            let alignedLen = (frame.count & (pageSize - 1)) == 0

            let inBuffer: any MTLBuffer
            if alignedAddr && alignedLen,
               let noCopy = pipelines.device.makeBuffer(
                   bytesNoCopy: UnsafeMutableRawPointer(mutating: base),
                   length: frame.count,
                   options: .storageModeShared,
                   deallocator: nil
               ) {
                inBuffer = noCopy
                let strideU32 = UInt32(bytesPerRow)
                for i in 0..<count {
                    let (x, y) = tileXY[i]
                    descPtr[i] = TileDesc(srcOffsetBytes: UInt32(y * bytesPerRow + x * 4),
                                          srcRowStride: strideU32)
                }
            } else {
                let dstBase = stagingInBuf.contents()
                for i in 0..<count {
                    let (x, y) = tileXY[i]
                    let dstTile = dstBase.advanced(by: i * Self.tileByteCount)
                    let srcTile = base.advanced(by: y * bytesPerRow + x * 4)
                    for row in 0..<Self.tileSize {
                        dstTile.advanced(by: row * 256).copyMemory(from: srcTile.advanced(by: row * bytesPerRow),
                                                                   byteCount: 256)
                    }
                    descPtr[i] = TileDesc(srcOffsetBytes: UInt32(i * Self.tileByteCount), srcRowStride: 256)
                }
                inBuffer = stagingInBuf
            }
            return submit(inBuffer: inBuffer, count: count, pixelFormat: pixelFormat)
        }
    }

    /// Waits for an in-flight batch to finish and returns a zero-copy view of the encoded tiles.
    public func finish(_ pending: PendingBatch) -> BatchResult? {
        pending.cmdBuf.waitUntilCompleted()
        guard pending.cmdBuf.status == .completed,
              let outBytesBuf, let outLensBuf else { return nil }
        let bytes = UnsafeRawBufferPointer(start: outBytesBuf.contents(),
                                           count: pending.count * Self.tileByteCount)
        let lens = UnsafeBufferPointer(
            start: outLensBuf.contents().bindMemory(to: UInt32.self, capacity: pending.count),
            count: pending.count)
        let gpuUS = (pending.cmdBuf.gpuEndTime - pending.cmdBuf.gpuStartTime) * 1_000_000.0
        let schedUS = (pending.cmdBuf.gpuStartTime - pending.cmdBuf.kernelStartTime) * 1_000_000.0
        return BatchResult(count: pending.count, outBytes: bytes, outLens: lens,
                           gpuUS: gpuUS, schedUS: schedUS)
    }

    /// Synchronous convenience wrapper encoding `count` tightly-packed 64×64 tiles.
    public func encodeBatchTight(
        tiles: UnsafeRawBufferPointer, count: Int, pixelFormat: PixelInputFormat = .bgra8
    ) -> BatchResult? {
        guard let pending = beginBatchTight(tiles: tiles, count: count, pixelFormat: pixelFormat) else { return nil }
        return finish(pending)
    }

    /// Synchronous convenience wrapper encoding `tileXY.count` 64×64 tiles from a strided frame.
    public func encodeBatchStrided(
        frame: UnsafeRawBufferPointer,
        bytesPerRow: Int,
        tileXY: UnsafeBufferPointer<(x: Int, y: Int)>,
        pixelFormat: PixelInputFormat = .bgra8
    ) -> BatchResult? {
        guard let pending = beginBatchStrided(frame: frame, bytesPerRow: bytesPerRow,
                                              tileXY: tileXY, pixelFormat: pixelFormat) else {
            return nil
        }
        return finish(pending)
    }

    /// Benchmarks each of the 3 GPU compute passes individually (separate command buffers with
    /// hardware `gpuStartTime`/`gpuEndTime`) for performance attribution.
    public func profileStagesTight(
        tiles: UnsafeRawBufferPointer, count: Int
    ) -> (transformUS: Double, lz77US: Double, huffmanUS: Double) {
        guard count > 0, let base = tiles.baseAddress, tiles.count >= count * Self.tileByteCount,
              ensureCapacity(count), let descsBuf, let stagingInBuf,
              let workPixelsBuf, let metasBuf, let scratchesBuf, let tokensBuf,
              let outBytesBuf, let outLensBuf,
              let bucket0Buf, let bucket1Buf, let bucket2Buf, let bucketCntsBuf
        else { return (0, 0, 0) }

        let pageSize = Int(getpagesize())
        let inBuffer: any MTLBuffer
        if (Int(bitPattern: base) & (pageSize - 1)) == 0 && (tiles.count & (pageSize - 1)) == 0,
           let noCopy = pipelines.device.makeBuffer(bytesNoCopy: UnsafeMutableRawPointer(mutating: base),
                                                    length: tiles.count, options: .storageModeShared, deallocator: nil) {
            inBuffer = noCopy
        } else {
            stagingInBuf.contents().copyMemory(from: base, byteCount: count * Self.tileByteCount)
            inBuffer = stagingInBuf
        }
        let descPtr = descsBuf.contents().bindMemory(to: TileDesc.self, capacity: count)
        for i in 0..<count {
            descPtr[i] = TileDesc(srcOffsetBytes: UInt32(i * Self.tileByteCount), srcRowStride: 256)
        }

        var countU32 = UInt32(count)
        var modeU32 = PixelInputFormat.bgra8.rawValue
        let tgGrid = MTLSize(width: count, height: 1, depth: 1)
        let tgSize = MTLSize(width: 32, height: 1, depth: 1)

        func runPass(zeroBuckets: Bool = false, _ encode: (any MTLComputeCommandEncoder) -> Void) -> Double {
            guard let cb = queue.makeCommandBuffer() else { return 0 }
            if zeroBuckets, let blit = cb.makeBlitCommandEncoder() {
                blit.fill(buffer: bucketCntsBuf, range: 0..<16, value: 0)
                blit.endEncoding()
            }
            guard let e = cb.makeComputeCommandEncoder() else { return 0 }
            encode(e)
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            return (cb.gpuEndTime - cb.gpuStartTime) * 1_000_000.0
        }

        let t1 = runPass(zeroBuckets: true) { enc in
            enc.setComputePipelineState(pipelines.transformPSO)
            enc.setBuffer(inBuffer, offset: 0, index: 0)
            enc.setBuffer(descsBuf, offset: 0, index: 1)
            enc.setBuffer(workPixelsBuf, offset: 0, index: 2)
            enc.setBuffer(metasBuf, offset: 0, index: 3)
            enc.setBuffer(scratchesBuf, offset: 0, index: 4)
            enc.setBuffer(tokensBuf, offset: 0, index: 5)
            enc.setBuffer(outBytesBuf, offset: 0, index: 6)
            enc.setBuffer(outLensBuf, offset: 0, index: 7)
            enc.setBuffer(bucket0Buf, offset: 0, index: 8)
            enc.setBuffer(bucket1Buf, offset: 0, index: 9)
            enc.setBuffer(bucket2Buf, offset: 0, index: 10)
            enc.setBuffer(bucketCntsBuf, offset: 0, index: 11)
            enc.setBytes(&countU32, length: MemoryLayout<UInt32>.stride, index: 12)
            enc.setBytes(&modeU32, length: MemoryLayout<UInt32>.stride, index: 13)
            enc.dispatchThreadgroups(tgGrid, threadsPerThreadgroup: tgSize)
        }
        let t2 = runPass { enc in
            enc.setComputePipelineState(pipelines.lz77PSO)
            enc.setBuffer(workPixelsBuf, offset: 0, index: 0)
            enc.setBuffer(metasBuf, offset: 0, index: 1)
            enc.setBuffer(tokensBuf, offset: 0, index: 2)
            enc.setBuffer(bucket0Buf, offset: 0, index: 3)
            enc.setBuffer(bucket1Buf, offset: 0, index: 4)
            enc.setBuffer(bucket2Buf, offset: 0, index: 5)
            enc.setBuffer(bucketCntsBuf, offset: 0, index: 6)
            enc.dispatchThreadgroups(tgGrid, threadsPerThreadgroup: tgSize)
        }
        let t3 = runPass { enc in
            enc.setComputePipelineState(pipelines.huffmanPSO)
            enc.setBuffer(workPixelsBuf, offset: 0, index: 0)
            enc.setBuffer(metasBuf, offset: 0, index: 1)
            enc.setBuffer(scratchesBuf, offset: 0, index: 2)
            enc.setBuffer(tokensBuf, offset: 0, index: 3)
            enc.setBuffer(outBytesBuf, offset: 0, index: 4)
            enc.setBuffer(outLensBuf, offset: 0, index: 5)
            enc.setBuffer(bucket0Buf, offset: 0, index: 6)
            enc.setBuffer(bucket1Buf, offset: 0, index: 7)
            enc.setBuffer(bucket2Buf, offset: 0, index: 8)
            enc.setBuffer(bucketCntsBuf, offset: 0, index: 9)
            enc.dispatchThreadgroups(tgGrid, threadsPerThreadgroup: tgSize)
        }
        return (t1, t2, t3)
    }

    private func submit(inBuffer: any MTLBuffer, count: Int, pixelFormat: PixelInputFormat) -> PendingBatch? {
        guard let descsBuf, let workPixelsBuf, let metasBuf, let scratchesBuf,
              let tokensBuf, let outBytesBuf, let outLensBuf,
              let bucket0Buf, let bucket1Buf, let bucket2Buf, let bucketCntsBuf,
              let cmdBuf = queue.makeCommandBuffer()
        else { return nil }

        // Zero bucket counters on the GPU (0 CPU sync).
        guard let blit = cmdBuf.makeBlitCommandEncoder() else { return nil }
        blit.fill(buffer: bucketCntsBuf, range: 0..<16, value: 0)
        blit.endEncoding()

        guard let enc = cmdBuf.makeComputeCommandEncoder() else { return nil }

        var countU32 = UInt32(count)
        var modeU32 = pixelFormat.rawValue
        let tgGrid = MTLSize(width: count, height: 1, depth: 1)
        let tgSize = MTLSize(width: 32, height: 1, depth: 1)

        // Pass 1: k_vp8l_transform
        enc.setComputePipelineState(pipelines.transformPSO)
        enc.setBuffer(inBuffer, offset: 0, index: 0)
        enc.setBuffer(descsBuf, offset: 0, index: 1)
        enc.setBuffer(workPixelsBuf, offset: 0, index: 2)
        enc.setBuffer(metasBuf, offset: 0, index: 3)
        enc.setBuffer(scratchesBuf, offset: 0, index: 4)
        enc.setBuffer(tokensBuf, offset: 0, index: 5)
        enc.setBuffer(outBytesBuf, offset: 0, index: 6)
        enc.setBuffer(outLensBuf, offset: 0, index: 7)
        enc.setBuffer(bucket0Buf, offset: 0, index: 8)
        enc.setBuffer(bucket1Buf, offset: 0, index: 9)
        enc.setBuffer(bucket2Buf, offset: 0, index: 10)
        enc.setBuffer(bucketCntsBuf, offset: 0, index: 11)
        enc.setBytes(&countU32, length: MemoryLayout<UInt32>.stride, index: 12)
        enc.setBytes(&modeU32, length: MemoryLayout<UInt32>.stride, index: 13)
        enc.dispatchThreadgroups(tgGrid, threadsPerThreadgroup: tgSize)

        // Pass 2: k_vp8l_lz77 (bucketed)
        enc.setComputePipelineState(pipelines.lz77PSO)
        enc.setBuffer(workPixelsBuf, offset: 0, index: 0)
        enc.setBuffer(metasBuf, offset: 0, index: 1)
        enc.setBuffer(tokensBuf, offset: 0, index: 2)
        enc.setBuffer(bucket0Buf, offset: 0, index: 3)
        enc.setBuffer(bucket1Buf, offset: 0, index: 4)
        enc.setBuffer(bucket2Buf, offset: 0, index: 5)
        enc.setBuffer(bucketCntsBuf, offset: 0, index: 6)
        enc.dispatchThreadgroups(tgGrid, threadsPerThreadgroup: tgSize)

        // Pass 3: k_vp8l_huffman_and_emit (bucketed)
        enc.setComputePipelineState(pipelines.huffmanPSO)
        enc.setBuffer(workPixelsBuf, offset: 0, index: 0)
        enc.setBuffer(metasBuf, offset: 0, index: 1)
        enc.setBuffer(scratchesBuf, offset: 0, index: 2)
        enc.setBuffer(tokensBuf, offset: 0, index: 3)
        enc.setBuffer(outBytesBuf, offset: 0, index: 4)
        enc.setBuffer(outLensBuf, offset: 0, index: 5)
        enc.setBuffer(bucket0Buf, offset: 0, index: 6)
        enc.setBuffer(bucket1Buf, offset: 0, index: 7)
        enc.setBuffer(bucket2Buf, offset: 0, index: 8)
        enc.setBuffer(bucketCntsBuf, offset: 0, index: 9)
        enc.dispatchThreadgroups(tgGrid, threadsPerThreadgroup: tgSize)

        enc.endEncoding()
        cmdBuf.commit()
        return PendingBatch(cmdBuf: cmdBuf, count: count)
    }
}
#endif
