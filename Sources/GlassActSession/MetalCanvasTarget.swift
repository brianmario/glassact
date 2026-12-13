import Foundation
import GlassActCore
import Metal
import QuartzCore

/// Shared Mac/iPad drawable ownership. Main owns the layer hierarchy and
/// geometry. nextDrawable can block for an occluded window, so the only
/// off-main layer access is drawable acquisition on a dedicated queue.
final class MetalCanvasTarget: @unchecked Sendable {
    let layer = CAMetalLayer()
    private let queue = DispatchQueue(label: "glassact.viewer.draw", qos: .userInteractive)
    @MainActor var redraw = true

    @MainActor init?(parent: CALayer) {
        guard let device = MetalCanvasRenderer.device else { return nil }
        layer.device = device
        layer.pixelFormat = .bgra8Unorm
        layer.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        layer.isOpaque = true
        layer.framebufferOnly = true
        layer.contentsGravity = .resize
        layer.actions = ["bounds": NSNull(), "position": NSNull(), "contents": NSNull()]
        parent.insertSublayer(layer, at: 0) // below the local cursor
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

    enum Result: @unchecked Sendable {
        case ready(any CAMetalDrawable)
        case retry
        case failed
    }

    func draw(_ renderer: MetalCanvasRenderer, completion: @escaping @Sendable (Result) -> Void) {
        queue.async { [self] in
            autoreleasepool {
                guard let drawable = layer.nextDrawable() else { return completion(.retry) }
                guard let command = renderer.encode(into: drawable.texture) else { return completion(.failed) }
                let result = Result.ready(drawable)
                command.addCompletedHandler { buffer in
                    completion(buffer.status == .completed ? result : .failed)
                }
                command.commit()
            }
        }
    }
}
