import CoreGraphics
import Foundation
import GlassActCore
import GlassActSync
import GlassActTransport
import GlassActWire
import Metal
import QuartzCore

/// Shared Mac/iPad drawable ownership. Main owns the layer hierarchy and
/// geometry. nextDrawable can block for an occluded window, so the only
/// off-main layer access is drawable acquisition on a dedicated queue.
final class MetalCanvasTarget: @unchecked Sendable {
    let layer = CAMetalLayer()
    private let queue = DispatchQueue(label: "glassact.viewer.draw", qos: .userInteractive)
    private let generationAtomic = Atomic<Int>(0)
    @MainActor var redraw = true
    @MainActor private(set) var colorMode: ColorMode = .sRGB8

    @MainActor init?(parent: CALayer, colorMode: ColorMode = .sRGB8) {
        guard let device = MetalCanvasRenderer.device else { return nil }
        layer.device = device
        layer.isOpaque = true
        layer.framebufferOnly = true
        layer.maximumDrawableCount = 2
        layer.contentsGravity = .resize
        layer.actions = ["bounds": NSNull(), "position": NSNull(), "contents": NSNull()]
        applyColorMode(colorMode)
        self.colorMode = colorMode
        parent.insertSublayer(layer, at: 0) // below the local cursor
    }

    @MainActor func configure(colorMode mode: ColorMode) {
        guard mode != colorMode else { return }
        applyColorMode(mode)
        colorMode = mode
        redraw = true
    }

    @MainActor private func applyColorMode(_ mode: ColorMode) {
        switch mode {
        case .sRGB8:
            layer.pixelFormat = .bgra8Unorm
            layer.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
            layer.wantsExtendedDynamicRangeContent = false
            layer.edrMetadata = nil
        case .p3_8:
            layer.pixelFormat = .bgra8Unorm
            layer.colorspace = CGColorSpace(name: CGColorSpace.displayP3)
            layer.wantsExtendedDynamicRangeContent = false
            layer.edrMetadata = nil
        case .p3_10:
            #if os(macOS)
            layer.pixelFormat = .bgr10a2Unorm
            #else
            // iPadOS CAMetalLayer does not support bgr10a2Unorm; rgba16Float
            // preserves full 10-bit precision on all Apple GPUs.
            layer.pixelFormat = .rgba16Float
            #endif
            layer.colorspace = CGColorSpace(name: CGColorSpace.displayP3)
            layer.wantsExtendedDynamicRangeContent = false
            layer.edrMetadata = nil
        case .p3HDR10:
            layer.pixelFormat = .rgba16Float
            layer.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)
            layer.wantsExtendedDynamicRangeContent = true
            layer.edrMetadata = CAEDRMetadata.isAvailable
                ? CAEDRMetadata.hdr10(displayInfo: nil, contentInfo: nil, opticalOutputScale: 203)
                : nil
        }
    }

    @MainActor func layout(in parent: CALayer, grid: TileGrid, scale: CGFloat) {
        layer.frame = parent.bounds
        layer.magnificationFilter = parent.magnificationFilter
        // Render downscales at the displayed resolution. Above 1:1 let
        // Core Animation magnify the full-resolution drawable so pinch zoom
        // cannot grow the swap chain beyond the size of the source.
        let size = CGSize(width: max(1, min(CGFloat(grid.width), (parent.bounds.width * scale).rounded())),
                          height: max(1, min(CGFloat(grid.height), (parent.bounds.height * scale).rounded())))
        if size != layer.drawableSize {
            layer.drawableSize = size
            redraw = true
        }
    }

    @MainActor func setGeneration(_ generation: Int) {
        generationAtomic.store(generation, ordering: .relaxed)
    }

    enum Result: Sendable {
        case completed
        case stale
        case retry
        case failed
    }

    func draw(
        _ renderer: MetalCanvasRenderer,
        generation: Int,
        onPresented: @escaping @Sendable (_ presentedUS: UInt64?) -> Void,
        completion: @escaping @Sendable (Result) -> Void
    ) {
        queue.async { [self] in
            autoreleasepool {
                guard generationAtomic.load(ordering: .relaxed) == generation else {
                    return completion(.stale)
                }
                guard let drawable = layer.nextDrawable() else { return completion(.retry) }
                guard generationAtomic.load(ordering: .relaxed) == generation else {
                    return completion(.stale)
                }
                guard let command = renderer.encode(into: drawable.texture) else { return completion(.failed) }
                guard generationAtomic.load(ordering: .relaxed) == generation else {
                    return completion(.stale)
                }
                drawable.addPresentedHandler { presentedDrawable in
                    let pt = presentedDrawable.presentedTime
                    guard pt > 0 else {
                        onPresented(nil)
                        return
                    }
                    let callbackNowUS = MonotonicClock.nowUS
                    let callbackMedia = CACurrentMediaTime()
                    let presentedUS: UInt64
                    if pt <= callbackMedia + 0.050 {
                        let deltaS = callbackMedia - pt
                        if deltaS >= 0 {
                            let deltaUS = UInt64((deltaS * 1_000_000).rounded())
                            presentedUS = callbackNowUS > deltaUS ? callbackNowUS - deltaUS : callbackNowUS
                        } else {
                            let aheadUS = UInt64(((-deltaS) * 1_000_000).rounded())
                            presentedUS = callbackNowUS &+ aheadUS
                        }
                    } else {
                        presentedUS = callbackNowUS
                    }
                    onPresented(presentedUS)
                }
                command.addCompletedHandler { buffer in
                    guard buffer.status == .completed else {
                        completion(.failed)
                        return
                    }
                    completion(.completed)
                }
                command.present(drawable)
                command.commit()
            }
        }
    }
}
