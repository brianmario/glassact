public import CoreMedia
import Foundation
import GlassActCore
import GlassActWire
public import ScreenCaptureKit

/// Fast display-only `SCShareableContent` helper: skips enumerating every offscreen window
/// across all Spaces (`excludingDesktopWindows: true, onScreenWindowsOnly: true`), falling back
/// once to the broad query only if CoreGraphics reports `wantedDisplayID` online while the
/// narrowed snapshot omitted it.
enum ShareableDisplays {
    static func fetch(requiring wantedDisplayID: CGDirectDisplayID? = nil) async throws -> [SCDisplay] {
        let narrow = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
        if let wanted = wantedDisplayID,
           wanted != 0,
           !narrow.displays.contains(where: { $0.displayID == wanted }),
           CGDisplayIsOnline(wanted) != 0 {
            let broad = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            return broad.displays
        }
        if narrow.displays.isEmpty {
            let broad = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            return broad.displays
        }
        return narrow.displays
    }
}

/// `CaptureBackend` over ScreenCaptureKit (§4.1).
public struct ScreenCaptureKitBackend: CaptureBackend {
    /// Every stream's sample handler queue.
    private let queue = DispatchQueue(label: "glassact.host.capture", qos: .userInteractive)

    private let audio: SystemAudioCapture?

    public init() { audio = nil }

    init(audio: SystemAudioCapture?) { self.audio = audio }

    public func content(for target: CaptureTarget) async throws -> CaptureContent<SCContentFilter> {
        switch target {
        case let .window(windowID):
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            guard let window = content.windows.first(where: { $0.windowID == CGWindowID(windowID) }) else {
                throw CaptureError.windowClosed
            }
            return CaptureContent(filter: SCContentFilter(desktopIndependentWindow: window), displayID: nil)
        case let .display(wanted):
            let displays = try await ShareableDisplays.fetch(requiring: wanted)
            guard let display = CaptureTarget.pick(displays, wanted: wanted, id: \.displayID)
            else { throw CaptureError.noDisplay }
            return CaptureContent(filter: SCContentFilter(display: display, excludingWindows: []),
                                  displayID: display.displayID)
        }
    }

    public func makeStream(filter: SCContentFilter, settings: CaptureSettings, frames: LatestFrameSlot,
                           onFrame: @escaping @Sendable () -> Void,
                           onStop: @escaping @Sendable (CaptureStop) -> Void) throws -> SCKCaptureStream {
        try SCKCaptureStream(filter: filter, settings: settings, queue: queue, audio: audio,
                             frames: frames, onFrame: onFrame, onStop: onStop)
    }

    public func screenRecordingAllowed() -> Bool { CGPreflightScreenCaptureAccess() }
}

/// One `SCStream`.
///
/// `@unchecked Sendable`: it's driven from main-actor tasks, and the output
/// callbacks touch only the screen and audio output objects.
public final class SCKCaptureStream: CaptureStream, @unchecked Sendable {
    private let stream: SCStream
    /// The stream's output and delegate. Its own object, holding nothing
    /// that holds the stream: a superseded stream that never started is
    /// simply released.
    private let output: Output
    private let audio: SystemAudioCapture?
    /// `updateConfiguration` REPLACES the configuration, so changes mutate
    /// this original: a fresh SCStreamConfiguration would reset dimensions
    /// and pixel format to defaults and break capture.
    private let configuration = SCStreamConfiguration()

    init(filter: SCContentFilter, settings: CaptureSettings, queue: DispatchQueue,
         audio: SystemAudioCapture?, frames: LatestFrameSlot,
         onFrame: @escaping @Sendable () -> Void, onStop: @escaping @Sendable (CaptureStop) -> Void) throws {
        configuration.queueDepth = 3
        configuration.capturesAudio = false
        // Only a full display can share system audio. A window filter
        // must never disclose sound from other apps.
        let candidate = filter.style == .display ? audio : nil
        if candidate != nil {
            configuration.sampleRate = SystemAudioCodec.sampleRate
            configuration.channelCount = 2
            configuration.excludesCurrentProcessAudio = true
        }
        Self.configure(configuration, settings)
        output = Output(frames: frames, onFrame: onFrame, onStop: onStop)
        // SCStream copies the configuration here: it must be complete first.
        stream = SCStream(filter: filter, configuration: configuration, delegate: output)
        try stream.addStreamOutput(output, type: .screen, sampleHandlerQueue: queue)
        if let candidate, (try? stream.addStreamOutput(candidate, type: .audio,
                                                      sampleHandlerQueue: candidate.queue)) != nil {
            self.audio = candidate
        } else {
            self.audio = nil // audio unavailable must never prevent screen sharing
        }
    }

    private static func configure(_ configuration: SCStreamConfiguration, _ settings: CaptureSettings) {
        configuration.width = settings.width
        configuration.height = settings.height
        configuration.minimumFrameInterval = CMTime(value: 1, timescale: Int32(clamping: settings.framesPerSecond))
        configuration.showsCursor = settings.showsCursor
        switch settings.colorMode {
        case .sRGB8:
            if #available(macOS 15.0, *) {
                configuration.captureDynamicRange = .SDR
            }
            configuration.pixelFormat = kCVPixelFormatType_32BGRA
            configuration.colorSpaceName = CGColorSpace.sRGB
        case .p3_8:
            if #available(macOS 15.0, *) {
                configuration.captureDynamicRange = .SDR
            }
            configuration.pixelFormat = kCVPixelFormatType_32BGRA
            configuration.colorSpaceName = CGColorSpace.displayP3
        case .p3_10:
            if #available(macOS 15.0, *) {
                configuration.captureDynamicRange = .SDR
            }
            configuration.pixelFormat = kCVPixelFormatType_ARGB2101010LEPacked
            configuration.colorSpaceName = CGColorSpace.displayP3
        case .p3HDR10:
            // Set captureDynamicRange first: Apple's setter updates pixelFormat
            // and colorSpaceName when switching to HDR, after which we pin our
            // wire format ('l10r' RGB10A2 + Display P3 PQ).
            #if arch(arm64)
            if #available(macOS 15.0, *) {
                configuration.captureDynamicRange = .hdrCanonicalDisplay
            }
            #else
            if #available(macOS 15.0, *) {
                configuration.captureDynamicRange = .SDR
            }
            #endif
            configuration.pixelFormat = kCVPixelFormatType_ARGB2101010LEPacked
            configuration.colorSpaceName = CGColorSpace.displayP3_PQ
        }
    }

    public func start() async throws {
        try await stream.startCapture()
    }

    public func stop() async {
        audio?.select(ObjectIdentifier(stream), enabled: false)
        try? await stream.stopCapture()
    }

    /// Main thread. The change lands in `configuration` now, in call
    /// order, and every update sends that one object: updates that finish
    /// out of order still leave the stream at the latest settings.
    public func apply(_ settings: CaptureSettings) {
        Self.configure(configuration, settings)
        configuration.capturesAudio = audio != nil && settings.capturesAudio
        audio?.select(ObjectIdentifier(stream), enabled: configuration.capturesAudio)
        let update = Unchecked((stream, configuration))
        Task { @MainActor in try? await update.value.0.updateConfiguration(update.value.1) }
    }

    public var isStalled: Bool {
        // Earlier systems have no `isCapturing`; there a silent stop shows
        // only as a frozen picture.
        guard #available(macOS 27, *) else { return false }
        return !stream.isCapturing
    }

    private final class Output: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
        private let frames: LatestFrameSlot
        private let onFrame: @Sendable () -> Void
        private let onStop: @Sendable (CaptureStop) -> Void

        init(frames: LatestFrameSlot, onFrame: @escaping @Sendable () -> Void,
             onStop: @escaping @Sendable (CaptureStop) -> Void) {
            self.frames = frames
            self.onFrame = onFrame
            self.onStop = onStop
        }

        // The capture queue → latest slot → the consumer.
        func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
                    of type: SCStreamOutputType) {
            guard type == .screen, sampleBuffer.isValid,
                  let attachments = FrameInfo.attachments(of: sampleBuffer),
                  FrameInfo.isComplete(attachments) else { return }
            frames.publish(sampleBuffer)
            onFrame()
        }

        func stream(_ stream: SCStream, didStopWithError error: any Error) {
            let ns = error as NSError
            if ns.domain == SCStreamErrorDomain && ns.code == SCStreamError.Code.userStopped.rawValue {
                onStop(.userStopped)
            } else {
                onStop(.system("\(error.localizedDescription) (\(ns.domain) \(ns.code))"))
            }
        }
    }
}
