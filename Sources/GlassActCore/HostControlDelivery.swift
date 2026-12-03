/// Control bytes, resets, and async replies are authorized by the transport
/// that delivered the request, not by whichever session happens to be current
/// when a queued block runs. A transport's callback can fire and be delayed
/// before reaching the engine queue while a new viewer is adopted; stale
/// deliveries must be dropped before any deframer or engine handler sees them.
public enum HostControlDelivery {
    /// Engine queue. Returns the engine that may act on bytes delivered by
    /// `transport`: `current`, only while `transport` is the active
    /// `sessionTransport` and `current` was created on `transport`.
    /// `nil` = stale delivery; drop it before any deframer sees it.
    public static func engine(current: HostEngine?, sessionTransport: AnyObject?,
                              deliveredBy transport: AnyObject?) -> HostEngine? {
        guard let current, let transport, let sessionTransport,
              sessionTransport === transport,
              current.isBound(to: transport) else { return nil }
        return current
    }
}
