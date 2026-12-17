import CoreVideo
import Foundation
import GlassActSync
package import GlassActWire
package import Metal

/// §5. One persistent canvas texture (`bgra8Unorm` or `bgr10a2Unorm`) and one
/// byte of source selection per tile. `prepare()` runs on the apply queue.
/// From then until GPU completion the display link's single-flight gate gives
/// the render queue and GPU exclusive use of these resources. No wait on
/// either main or apply.
package final class MetalCanvasRenderer: @unchecked Sendable {
    private final class Pipeline: @unchecked Sendable {
        let device: any MTLDevice
        private let vertex: any MTLFunction
        private let fragment: any MTLFunction
        private let states: Mutex<[UInt: any MTLRenderPipelineState]>

        init?() {
            guard let device = MTLCreateSystemDefaultDevice(),
                  let library = try? device.makeLibrary(source: MetalCanvasShader.source, options: nil),
                  let vertex = library.makeFunction(name: "canvasVertex"),
                  let fragment = library.makeFunction(name: "canvasFragment") else { return nil }
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vertex
            desc.fragmentFunction = fragment
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            guard let bgraState = try? device.makeRenderPipelineState(descriptor: desc) else { return nil }
            self.device = device
            self.vertex = vertex
            self.fragment = fragment
            self.states = Mutex([MTLPixelFormat.bgra8Unorm.rawValue: bgraState])
        }

        func state(for pixelFormat: MTLPixelFormat) -> (any MTLRenderPipelineState)? {
            if let existing = states.withLock({ $0[pixelFormat.rawValue] }) {
                return existing
            }
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vertex
            desc.fragmentFunction = fragment
            desc.colorAttachments[0].pixelFormat = pixelFormat
            guard let built = try? device.makeRenderPipelineState(descriptor: desc) else { return nil }
            states.withLock { $0[pixelFormat.rawValue] = built }
            return built
        }
    }

    private static let pipeline = Pipeline()
    package static var device: (any MTLDevice)? { pipeline?.device }

    private let pipeline: Pipeline
    private let commands: any MTLCommandQueue
    private let cache: CVMetalTextureCache
    private let canvas: any MTLTexture
    private let mask: any MTLBuffer
    private let pass = MTLRenderPassDescriptor()
    private var dirty: [Int] = []
    private var primed = false
    private var planes0: Planes?
    private var planes1: Planes?
    package var hasNativeVideo: Bool { planes0 != nil || planes1 != nil }
    package var activeNativeVideoSlots: Int { (planes0 != nil ? 1 : 0) + (planes1 != nil ? 1 : 0) }
    package let grid: TileGrid
    package let colorMode: ColorMode
    package private(set) var captureTimestampsUS: [UInt64] = []
    /// Host capture timestamp (µs) of the newest video region frame prepared for this draw (`0` if tile-only).
    package private(set) var latestVideoCaptureUS: UInt64 = 0
    private(set) var uploadedTiles = 0

    package init?(grid: TileGrid, colorMode: ColorMode = .sRGB8) {
        guard let pipeline = Self.pipeline, let commands = pipeline.device.makeCommandQueue() else { return nil }
        let device = pipeline.device
        let pixelFormat: MTLPixelFormat = colorMode.is10Bit ? .bgr10a2Unorm : .bgra8Unorm
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: pixelFormat, width: grid.width,
                                                            height: grid.height, mipmapped: false)
        desc.usage = .shaderRead
        desc.storageMode = .shared
        #if os(macOS)
        if !device.hasUnifiedMemory { desc.storageMode = .managed }
        #endif
        var cache: CVMetalTextureCache?
        guard CVMetalTextureCacheCreate(nil, nil, device, nil, &cache) == kCVReturnSuccess, let cache,
              let canvas = device.makeTexture(descriptor: desc),
              let mask = device.makeBuffer(length: grid.count, options: .storageModeShared) else { return nil }
        self.pipeline = pipeline
        self.commands = commands
        self.grid = grid
        self.colorMode = colorMode
        self.cache = cache
        self.canvas = canvas
        self.mask = mask
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        dirty.reserveCapacity(grid.count)
        captureTimestampsUS.reserveCapacity(8192)
    }

    /// Keep the CVMetalTexture wrappers as well as the image alive through
    /// completion. Retaining only the MTLTextures lets the decoder pool reuse the surface.
    private struct Planes {
        let frame: NativeVideoFrame
        let y: CVMetalTexture
        let uv: CVMetalTexture?

        init?(_ frame: NativeVideoFrame, cache: CVMetalTextureCache) {
            if frame.isBGRA {
                var texture: CVMetalTexture?
                guard CVMetalTextureCacheCreateTextureFromImage(
                    nil, cache, frame.buffer, nil, .bgra8Unorm,
                    CVPixelBufferGetWidth(frame.buffer), CVPixelBufferGetHeight(frame.buffer),
                    0, &texture) == kCVReturnSuccess, let texture, CVMetalTextureGetTexture(texture) != nil
                else { return nil }
                self.frame = frame
                self.y = texture
                self.uv = nil
                return
            }
            func plane(_ index: Int, _ format: MTLPixelFormat) -> CVMetalTexture? {
                var texture: CVMetalTexture?
                guard CVMetalTextureCacheCreateTextureFromImage(
                    nil, cache, frame.buffer, nil, format,
                    CVPixelBufferGetWidthOfPlane(frame.buffer, index), CVPixelBufferGetHeightOfPlane(frame.buffer, index),
                    index, &texture) == kCVReturnSuccess, let texture, CVMetalTextureGetTexture(texture) != nil
                else { return nil }
                return texture
            }
            let yFmt: MTLPixelFormat = frame.is10Bit ? .r16Unorm : .r8Unorm
            let uvFmt: MTLPixelFormat = frame.is10Bit ? .rg16Unorm : .rg8Unorm
            guard let y = plane(0, yFmt), let uv = plane(1, uvFmt) else { return nil }
            self.frame = frame
            self.y = y
            self.uv = uv
        }
    }

    package enum Preparation { case idle, ready, failed }

    /// An obscured window can miss a drawable. Redraw the existing texture
    /// on retry and on a change of drawable size even when the host is idle.
    package func prepare(from engine: ViewerEngine, redraw: Bool = false) -> Preparation {
        guard engine.grid == grid, engine.colorMode == colorMode else { return .idle }
        engine.drainDirtyTiles(into: &dirty)
        uploadedTiles = 0
        guard !primed || !dirty.isEmpty || redraw else { return .idle }
        let ok = engine.withMetalSources { base, overlay, frame0, frame1, tileSource in
            if let frame0 {
                if planes0?.frame.buffer !== frame0.buffer {
                    guard let imported = Planes(frame0, cache: cache) else { return false }
                    planes0 = imported
                }
            } else {
                planes0 = nil
            }
            if let frame1 {
                if planes1?.frame.buffer !== frame1.buffer {
                    guard let imported = Planes(frame1, cache: cache) else { return false }
                    planes1 = imported
                }
            } else {
                planes1 = nil
            }
            let sources = mask.contents().assumingMemoryBound(to: UInt8.self)
            @inline(__always)
            func resolvedMask(tile: Int, x: Int, y: Int) -> UInt8 {
                let kind = tileSource(tile)
                if kind == 1, let f = frame0,
                   x >= f.x && y >= f.y && x < f.x + f.width && y < f.y + f.height {
                    return 1
                }
                if kind == 2, let f = frame1,
                   x >= f.x && y >= f.y && x < f.x + f.width && y < f.y + f.height {
                    return 2
                }
                return kind == 0 ? 0 : 3
            }
            // A new tile record or REVEAL always marks its tile. Defer a
            // hidden canvas upload until then. Coalesce adjacent tiles of
            // the same CPU source into one replace per horizontal span.
            var i = 0
            let n = primed ? dirty.count : grid.count
            while i < n {
                let first = primed ? dirty[i] : i
                let (x, y, _, h) = grid.rect(of: first)
                let kind = resolvedMask(tile: first, x: x, y: y)
                if kind == 1 || kind == 2 {
                    sources[first] = kind
                    i += 1
                    continue
                }
                guard let src = kind == 3 ? overlay?.baseAddress : base.baseAddress else { return false }
                var end = first
                repeat {
                    sources[end] = 0
                    i += 1
                    end += 1
                } while i < n && end % grid.cols != 0 && (!primed || dirty[i] == end)
                    && {
                        let (ex, ey, _, _) = grid.rect(of: end)
                        return resolvedMask(tile: end, x: ex, y: ey) == kind
                    }()
                let w = min(grid.width - x, (end - first) * TileGrid.tileSize)
                canvas.replace(region: MTLRegionMake2D(x, y, w, h), mipmapLevel: 0,
                               withBytes: src + (y * grid.width + x) * 4, bytesPerRow: grid.width * 4)
                uploadedTiles += end - first
            }
            return true
        }
        guard ok == true else { return .failed }
        primed = true
        engine.drainAppliedCaptureTimestamps(into: &captureTimestampsUS)
        latestVideoCaptureUS = engine.takeLatestAppliedVideoCaptureUS()
        return .ready
    }

    private struct VideoSlotParams {
        var coefficients: SIMD4<Float>
        var range: SIMD4<Float>
        var origin: SIMD2<Float>
        var chromaOffset: SIMD2<Float>

        static func from(_ frame: NativeVideoFrame?) -> VideoSlotParams {
            VideoSlotParams(
                coefficients: frame?.coefficients ?? .zero,
                range: frame?.range ?? SIMD4(0, 1, 128.0 / 255, 1),
                origin: frame.map { SIMD2(Float($0.x), Float($0.y)) } ?? .zero,
                chromaOffset: frame?.chromaOffset ?? .zero
            )
        }
    }

    private struct Parameters {
        var slot0: VideoSlotParams
        var slot1: VideoSlotParams
        var scale: SIMD2<Float>
        var columns: UInt32
        var nearest: UInt32
        var decodePQ: UInt32
        // Bit 0 = slot 0 samples BGRA/RGB directly from `luma0`; bit 1 = slot 1 from `luma1`.
        // MSL rounds the structure to float4 alignment (128 bytes total).
        var slotRGBMask: UInt32 = 0
        var pad1: UInt32 = 0
        var pad2: UInt32 = 0
    }

    /// Render queue. The caller schedules presentation and commits. The
    /// same render pass can target a readable texture in tests and benches.
    package func encode(into target: any MTLTexture) -> (any MTLCommandBuffer)? {
        guard primed,
              let renderState = pipeline.state(for: target.pixelFormat),
              let command = commands.makeCommandBuffer() else { return nil }
        pass.colorAttachments[0].texture = target
        defer { pass.colorAttachments[0].texture = nil }
        guard let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return nil }
        let nearest = target.width % grid.width == 0 && target.height % grid.height == 0
        let decodePQ: UInt32 = (colorMode.isHDR && target.pixelFormat == .rgba16Float) ? 1 : 0
        let slotRGBMask: UInt32 = (planes0?.frame.isBGRA == true ? 1 : 0)
            | (planes1?.frame.isBGRA == true ? 2 : 0)
        var params = Parameters(
            slot0: .from(planes0?.frame),
            slot1: .from(planes1?.frame),
            scale: SIMD2(Float(grid.width) / Float(target.width), Float(grid.height) / Float(target.height)),
            columns: UInt32(grid.cols), nearest: nearest ? 1 : 0, decodePQ: decodePQ,
            slotRGBMask: slotRGBMask)
        encoder.setRenderPipelineState(renderState)
        encoder.setFragmentTexture(canvas, index: 0)
        encoder.setFragmentTexture(planes0.flatMap { CVMetalTextureGetTexture($0.y) } ?? canvas, index: 1)
        encoder.setFragmentTexture(planes0?.uv.flatMap { CVMetalTextureGetTexture($0) } ?? canvas, index: 2)
        encoder.setFragmentTexture(planes1.flatMap { CVMetalTextureGetTexture($0.y) } ?? canvas, index: 3)
        encoder.setFragmentTexture(planes1?.uv.flatMap { CVMetalTextureGetTexture($0) } ?? canvas, index: 4)
        encoder.setFragmentBuffer(mask, offset: 0, index: 0)
        encoder.setFragmentBytes(&params, length: MemoryLayout<Parameters>.size, index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        return command
    }
}
