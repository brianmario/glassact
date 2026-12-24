import GlassActTransport
import GlassActWire

extension HostEngine {
    /// Structured, pixel-free instant telemetry snapshot of `HostEngine` (§13).
    /// Captured on demand on the engine's confining serial queue — zero work on
    /// the per-frame pixel path (`INV-7`, `INV-10`).
    public struct DiagnosticsSnapshot: Codable, Equatable, Sendable {
        public var state: String
        public var sessionOpen: Bool
        public var contentPaused: Bool
        public var mediaRevoked: Bool
        public var width: Int
        public var height: Int
        public var tileCount: Int
        public var colorMode: String
        public var negotiatedColorMode: String
        public var pixelFormat: UInt8
        public var captureFramesPerSecond: Int
        public var extraHelloCapsHex: String
        public var extraHelloCaps: [String]
        public var highRefreshNegotiated: Bool
        public var multiRegionNegotiated: Bool
        public var reducedFramesNegotiated: Bool
        public var cursorNegotiated: Bool
        public var lossyTilesNegotiated: Bool
        public var webpl10Negotiated: Bool
        public var diagnosticsBundleNegotiated: Bool
        public var hostEndpointsNegotiated: Bool
        public var negotiatedAudioCodecsHex: String
        public var negotiatedAudioEnhanced: Bool
        public var negotiatedAudioRedundancy: Bool
        public var negotiatedVideoCodecs: [String]
        public var allowedVideoCodecs: [String]
        public var activeVideoCodec: String
        public var gsc4UnavailableForCurrentGrid: Bool
        public var av1UnavailableForCurrentGrid: Bool
        public var tandemEnabled: Bool
        public var tandemActive: Bool
        public var srttUS: UInt64
        public var pingRTTLatestUS: UInt64
        public var pingRTTMinUS: UInt64?
        public var linkDeliveredBytesPerSecond: Int
        public var governorRateBytesPerSecond: Int
        public var datagramPaceRateBytesPerSecond: Int
        public var governorQueueUS: UInt64
        public var governorQueueCuts: Int
        public var governorSevereCuts: Int
        public var governorLossCuts: Int
        public var encodeDutyPercent: Int
        public var scaleReason: String
        public var bytesOut: Int
        public var tileBytesOut: Int
        public var datagramsSent: Int
        public var tilesSent: Int
        public var batchesSent: Int
        public var batchesDropped: Int
        public var acksReceived: Int
        public var keyframesSent: Int
        public var keyframeBytesSent: Int
        public var deltasSent: Int
        public var deltaNacksRepaired: Int
        public var scrollsSent: Int
        public var metalWebpBatches: Int
        public var metalWebpTiles: Int
        public var lossyTilesSent: Int
        public var videoRegionsFormed: Int
        public var videoRegionsDissolved: Int
        public var videoFramesSent: Int
        public var videoBytesSent: Int
        public var videoSyncBytesSent: Int
        public var videoBacklogSkips: Int
        public var videoPacingSkips: Int
        public var videoEncoderFullSkips: Int
        public var videoEncoderStalls: Int
        public var videoSyncRequests: Int
        public var inputUpdateCount: Int
        public var inputUpdateMeanUS: UInt64
        public var inputUpdateMaxUS: UInt64
    }

    /// Confined serial queue only: captures a value-type telemetry snapshot.
    public func diagnosticsSnapshot() -> DiagnosticsSnapshot {
        let stateString: String = switch state {
        case .idle: "idle"
        case .helloSent: "helloSent"
        case .running: "running"
        case .failed: "failed"
        }
        let videoName = activeVideoCodec == 0 ? "none" : VideoCodec.name(activeVideoCodec)
        let meanInputUS = stats.inputUpdateCount > 0
            ? stats.inputUpdateUSSum / UInt64(stats.inputUpdateCount)
            : 0
        return DiagnosticsSnapshot(
            state: stateString,
            sessionOpen: sessionOpen,
            contentPaused: contentPaused,
            mediaRevoked: mediaRevoked,
            width: grid.width,
            height: grid.height,
            tileCount: grid.count,
            colorMode: colorMode.description,
            negotiatedColorMode: negotiatedColorMode.description,
            pixelFormat: colorMode.pixelFormat,
            captureFramesPerSecond: captureFramesPerSecond,
            extraHelloCapsHex: DiagnosticsWireCaps.hex(extraHelloCaps),
            extraHelloCaps: DiagnosticsWireCaps.names(for: extraHelloCaps),
            highRefreshNegotiated: highRefreshNegotiated,
            multiRegionNegotiated: multiRegionNegotiated,
            reducedFramesNegotiated: reducedFramesNegotiated,
            cursorNegotiated: cursorNegotiated,
            lossyTilesNegotiated: lossyTilesNegotiated,
            webpl10Negotiated: webpl10Negotiated,
            diagnosticsBundleNegotiated: diagnosticsBundleNegotiated,
            hostEndpointsNegotiated: hostEndpointsNegotiated,
            negotiatedAudioCodecsHex: DiagnosticsWireCaps.hex(negotiatedAudioCodecs),
            negotiatedAudioEnhanced: negotiatedAudioEnhanced,
            negotiatedAudioRedundancy: negotiatedAudioRedundancy,
            negotiatedVideoCodecs: negotiatedVideoCodecs.map(VideoCodec.name),
            allowedVideoCodecs: allowedVideoCodecs.map(VideoCodec.name),
            activeVideoCodec: videoName,
            gsc4UnavailableForCurrentGrid: gsc4UnavailableForCurrentGrid,
            av1UnavailableForCurrentGrid: av1UnavailableForCurrentGrid,
            tandemEnabled: tandemEnabled,
            tandemActive: tandemActive,
            srttUS: srttUS,
            pingRTTLatestUS: pingRTTLatestUS,
            pingRTTMinUS: pingRTTMinUS == .max ? nil : pingRTTMinUS,
            linkDeliveredBytesPerSecond: linkDeliveredBytesPerSecond,
            governorRateBytesPerSecond: stats.governorRate,
            datagramPaceRateBytesPerSecond: stats.datagramPaceRate,
            governorQueueUS: stats.governorQueueUS,
            governorQueueCuts: stats.governorQueueCuts,
            governorSevereCuts: stats.governorSevereCuts,
            governorLossCuts: stats.governorLossCuts,
            encodeDutyPercent: stats.encodeDutyPercent,
            scaleReason: scaleReason,
            bytesOut: stats.bytesOut,
            tileBytesOut: stats.tileBytesOut,
            datagramsSent: stats.datagramsSent,
            tilesSent: stats.tilesSent,
            batchesSent: stats.batchesSent,
            batchesDropped: stats.batchesDropped,
            acksReceived: stats.acksReceived,
            keyframesSent: stats.keyframesSent,
            keyframeBytesSent: stats.keyframeBytesSent,
            deltasSent: stats.deltasSent,
            deltaNacksRepaired: stats.deltaNacksRepaired,
            scrollsSent: stats.scrollsSent,
            metalWebpBatches: stats.metalWebpBatches,
            metalWebpTiles: stats.metalWebpTiles,
            lossyTilesSent: stats.lossyTilesSent,
            videoRegionsFormed: stats.videoRegionsFormed,
            videoRegionsDissolved: stats.videoRegionsDissolved,
            videoFramesSent: stats.videoFramesSent,
            videoBytesSent: stats.videoBytesSent,
            videoSyncBytesSent: stats.videoSyncBytesSent,
            videoBacklogSkips: stats.videoBacklogSkips,
            videoPacingSkips: stats.videoPacingSkips,
            videoEncoderFullSkips: stats.videoEncoderFullSkips,
            videoEncoderStalls: stats.videoEncoderStalls,
            videoSyncRequests: stats.videoSyncRequests,
            inputUpdateCount: stats.inputUpdateCount,
            inputUpdateMeanUS: meanInputUS,
            inputUpdateMaxUS: stats.inputUpdateMaxUS
        )
    }
}

extension ViewerEngine {
    /// Structured, pixel-free instant telemetry snapshot of `ViewerEngine` (§13).
    /// Captured on demand on the engine's confining serial queue.
    public struct DiagnosticsSnapshot: Codable, Equatable, Sendable {
        public var state: String
        public var width: Int
        public var height: Int
        public var tileCount: Int
        public var colorMode: String
        public var hasCurrentPicture: Bool
        public var hostCapsHex: String
        public var hostCaps: [String]
        public var hostAcceptsLogs: Bool
        public var hostSupportsDiagnosticsBundle: Bool
        public var hostSupportsEndpoints: Bool
        public var activeVideoCodec: String?
        public var hostClockOffsetEstimateUS: Int64?
        public var bytesIn: Int
        public var datagramsReceived: Int
        public var malformedDatagrams: Int
        public var acksSent: Int
        public var recordsApplied: Int
        public var recordsStale: Int
        public var recordsSkipped: Int
        public var recordsRejectedNacked: Int
        public var keyframesApplied: Int
        public var keyframesDropped: Int
        public var deltasApplied: Int
        public var deltaBaseMisses: Int
        public var scrollsApplied: Int
        public var cacheStores: Int
        public var cacheRefsApplied: Int
        public var cacheRefMisses: Int
        public var lossyPaintsApplied: Int
        public var lossyTilesApplied: Int
        public var reasmExpired: Int
        public var videoStarts: Int
        public var videoStops: Int
        public var videoFramesApplied: Int
        public var videoDropped: Int
        public var videoDecodeFailures: Int
        public var videoResyncDrops: Int
        public var videoDecoderStalls: Int
        public var videoSyncRequests: Int
    }

    /// Confined serial queue only: captures a value-type telemetry snapshot.
    public func diagnosticsSnapshot() -> DiagnosticsSnapshot {
        let stateString: String = switch state {
        case .awaitingHello: "awaitingHello"
        case .running: "running"
        case .failed: "failed"
        }
        return DiagnosticsSnapshot(
            state: stateString,
            width: grid?.width ?? 0,
            height: grid?.height ?? 0,
            tileCount: grid?.count ?? 0,
            colorMode: colorMode.description,
            hasCurrentPicture: hasCurrentPicture,
            hostCapsHex: DiagnosticsWireCaps.hex(hostCaps),
            hostCaps: DiagnosticsWireCaps.names(for: hostCaps),
            hostAcceptsLogs: hostAcceptsLogs,
            hostSupportsDiagnosticsBundle: hostSupportsDiagnosticsBundle,
            hostSupportsEndpoints: hostSupportsEndpoints,
            activeVideoCodec: activeVideoCodec.map(VideoCodec.name),
            hostClockOffsetEstimateUS: hostClockOffsetEstimateUS,
            bytesIn: stats.bytesIn,
            datagramsReceived: stats.datagramsReceived,
            malformedDatagrams: stats.malformedDatagrams,
            acksSent: stats.acksSent,
            recordsApplied: stats.recordsApplied,
            recordsStale: stats.recordsStale,
            recordsSkipped: stats.recordsSkipped,
            recordsRejectedNacked: stats.recordsRejectedNacked,
            keyframesApplied: stats.keyframesApplied,
            keyframesDropped: stats.keyframesDropped,
            deltasApplied: stats.deltasApplied,
            deltaBaseMisses: stats.deltaBaseMisses,
            scrollsApplied: stats.scrollsApplied,
            cacheStores: stats.cacheStores,
            cacheRefsApplied: stats.cacheRefsApplied,
            cacheRefMisses: stats.cacheRefMisses,
            lossyPaintsApplied: stats.lossyPaintsApplied,
            lossyTilesApplied: stats.lossyTilesApplied,
            reasmExpired: stats.reasmExpired,
            videoStarts: stats.videoStarts,
            videoStops: stats.videoStops,
            videoFramesApplied: stats.videoFramesApplied,
            videoDropped: stats.videoDropped,
            videoDecodeFailures: stats.videoDecodeFailures,
            videoResyncDrops: stats.videoResyncDrops,
            videoDecoderStalls: stats.videoDecoderStalls,
            videoSyncRequests: stats.videoSyncRequests
        )
    }
}
