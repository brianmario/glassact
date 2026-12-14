public import CoreGraphics
public import GlassActCore
public import SwiftUI
#if os(macOS)
import AppKit
#elseif os(iOS)
import UIKit
#endif

/// Handle allowing SwiftUI owners to invoke imperative actions on a mounted
/// `GlassActShareView` (reconfigure, held-input release, iPad keyboard & zoom).
@MainActor
public final class GlassActShareViewHandle {
    public weak var view: GlassActCanvasView?

    public init() {}

    /// Releases any keys or mouse buttons currently held on the host.
    public func releaseHeldInput() {
        #if os(macOS)
        view?.releaseHeldInput()
        #elseif os(iOS)
        view?.releaseHeldKeys()
        #endif
    }

    #if os(iOS)
    /// Shows the iPad on-screen keyboard manually until the user dismisses it.
    public func showKeyboardManually() {
        view?.showKeyboardManually()
    }

    /// Resets local pinch zoom and pan back to fit.
    public func resetZoom() {
        view?.resetZoom()
    }
    #endif
}

/// Embeddable SwiftUI view presenting a Glass Act shared screen (#42).
///
/// Wraps `GlassActCanvasView` (`NSView` on macOS, `UIView` on iPadOS). Supports
/// both full remote control (`isInputEnabled: true`) and view-only presentation
/// (`isInputEnabled: false`, e.g. meeting screen shares). Works with either a
/// full `ViewerController` or a lightweight `ViewerSession` over any
/// `ViewerSessionTransport`.
public struct GlassActShareView: View {
    enum Source {
        case controller(ViewerController)
        case session(ViewerSession)
    }

    let source: Source
    let grid: TileGrid?
    let gridGeneration: Int?
    let isInputEnabled: Bool
    let panMode: Bool
    let isPresenting: Bool
    let handle: GlassActShareViewHandle?
    let onSizeSettled: ((CGSize) -> Void)?
    let onFirstResponderChanged: (() -> Void)?

    /// Presents a shared screen driven by a `ViewerController`.
    public init(
        controller: ViewerController,
        grid: TileGrid? = nil,
        gridGeneration: Int? = nil,
        isInputEnabled: Bool = true,
        panMode: Bool = false,
        isPresenting: Bool = true,
        handle: GlassActShareViewHandle? = nil,
        onSizeSettled: ((CGSize) -> Void)? = nil,
        onFirstResponderChanged: (() -> Void)? = nil
    ) {
        self.source = .controller(controller)
        self.grid = grid
        self.gridGeneration = gridGeneration
        self.isInputEnabled = isInputEnabled
        self.panMode = panMode
        self.isPresenting = isPresenting
        self.handle = handle
        self.onSizeSettled = onSizeSettled
        self.onFirstResponderChanged = onFirstResponderChanged
    }

    /// Presents a shared screen driven directly by a `ViewerSession` (for
    /// embedders bringing their own transport without `ViewerController`).
    public init(
        session: ViewerSession,
        grid: TileGrid? = nil,
        gridGeneration: Int? = nil,
        isInputEnabled: Bool = true,
        panMode: Bool = false,
        isPresenting: Bool = true,
        handle: GlassActShareViewHandle? = nil,
        onSizeSettled: ((CGSize) -> Void)? = nil,
        onFirstResponderChanged: (() -> Void)? = nil
    ) {
        self.source = .session(session)
        self.grid = grid
        self.gridGeneration = gridGeneration
        self.isInputEnabled = isInputEnabled
        self.panMode = panMode
        self.isPresenting = isPresenting
        self.handle = handle
        self.onSizeSettled = onSizeSettled
        self.onFirstResponderChanged = onFirstResponderChanged
    }

    public var body: some View {
        ShareViewRepresentable(
            source: source,
            grid: grid,
            gridGeneration: gridGeneration,
            isInputEnabled: isInputEnabled,
            panMode: panMode,
            isPresenting: isPresenting,
            handle: handle,
            onSizeSettled: onSizeSettled,
            onFirstResponderChanged: onFirstResponderChanged
        )
    }
}

#if os(macOS)
private struct ShareViewRepresentable: NSViewRepresentable {
    let source: GlassActShareView.Source
    let grid: TileGrid?
    let gridGeneration: Int?
    let isInputEnabled: Bool
    let panMode: Bool
    let isPresenting: Bool
    let handle: GlassActShareViewHandle?
    let onSizeSettled: ((CGSize) -> Void)?
    let onFirstResponderChanged: (() -> Void)?

    final class Coordinator {
        var gridGeneration: Int?
        var isPresenting = false
        weak var handle: GlassActShareViewHandle?
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> GlassActCanvasView {
        let autoAdopt = gridGeneration == nil
        let view: GlassActCanvasView
        switch source {
        case let .controller(controller):
            view = GlassActCanvasView(controller: controller, grid: grid,
                                      panMode: panMode, isInputEnabled: isInputEnabled,
                                      autoAdoptGrid: autoAdopt)
        case let .session(session):
            view = GlassActCanvasView(session: session, grid: grid,
                                      panMode: panMode, isInputEnabled: isInputEnabled,
                                      autoAdoptGrid: autoAdopt)
        }
        view.onSizeSettled = onSizeSettled
        view.onFirstResponderChanged = onFirstResponderChanged
        context.coordinator.gridGeneration = gridGeneration
        context.coordinator.isPresenting = isPresenting
        context.coordinator.handle = handle
        handle?.view = view
        if isPresenting { view.startPresenting() }
        return view
    }

    func updateNSView(_ view: GlassActCanvasView, context: Context) {
        view.isInputEnabled = isInputEnabled
        view.panMode = panMode
        view.onSizeSettled = onSizeSettled
        view.onFirstResponderChanged = onFirstResponderChanged
        context.coordinator.handle = handle
        handle?.view = view
        if context.coordinator.isPresenting != isPresenting {
            context.coordinator.isPresenting = isPresenting
            if isPresenting { view.startPresenting() } else { view.stopPresenting() }
        }
        if let gridGeneration, context.coordinator.gridGeneration != gridGeneration {
            context.coordinator.gridGeneration = gridGeneration
            if let grid {
                if case let .controller(controller) = source {
                    view.reconfigure(grid: grid, colorMode: controller.colorMode)
                } else {
                    view.reconfigure(grid: grid)
                }
            }
        }
    }

    static func dismantleNSView(_ view: GlassActCanvasView, coordinator: Coordinator) {
        view.releaseHeldInput()
        view.stopPresenting()
        if coordinator.handle?.view === view { coordinator.handle?.view = nil }
    }
}
#elseif os(iOS)
private struct ShareViewRepresentable: UIViewRepresentable {
    let source: GlassActShareView.Source
    let grid: TileGrid?
    let gridGeneration: Int?
    let isInputEnabled: Bool
    let panMode: Bool
    let isPresenting: Bool
    let handle: GlassActShareViewHandle?
    let onSizeSettled: ((CGSize) -> Void)?
    let onFirstResponderChanged: (() -> Void)?

    final class Coordinator {
        var gridGeneration: Int?
        var isPresenting = false
        weak var handle: GlassActShareViewHandle?
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> GlassActCanvasView {
        let autoAdopt = gridGeneration == nil
        let view: GlassActCanvasView
        switch source {
        case let .controller(controller):
            view = GlassActCanvasView(controller: controller, grid: grid,
                                      isInputEnabled: isInputEnabled,
                                      autoAdoptGrid: autoAdopt)
        case let .session(session):
            view = GlassActCanvasView(session: session, grid: grid,
                                      isInputEnabled: isInputEnabled,
                                      autoAdoptGrid: autoAdopt)
        }
        view.onSizeSettled = onSizeSettled
        context.coordinator.gridGeneration = gridGeneration
        context.coordinator.isPresenting = isPresenting
        context.coordinator.handle = handle
        handle?.view = view
        if isPresenting { view.startPresenting() }
        return view
    }

    func updateUIView(_ view: GlassActCanvasView, context: Context) {
        view.isInputEnabled = isInputEnabled
        view.onSizeSettled = onSizeSettled
        context.coordinator.handle = handle
        handle?.view = view
        if context.coordinator.isPresenting != isPresenting {
            context.coordinator.isPresenting = isPresenting
            if isPresenting { view.startPresenting() } else { view.stopPresenting() }
        }
        if let gridGeneration, context.coordinator.gridGeneration != gridGeneration {
            context.coordinator.gridGeneration = gridGeneration
            if let grid {
                if case let .controller(controller) = source {
                    view.reconfigure(grid: grid, colorMode: controller.colorMode)
                } else {
                    view.reconfigure(grid: grid)
                }
            }
        }
    }

    static func dismantleUIView(_ view: GlassActCanvasView, coordinator: Coordinator) {
        view.releaseHeldKeys()
        view.stopPresenting()
        if coordinator.handle?.view === view { coordinator.handle?.view = nil }
    }
}
#endif
