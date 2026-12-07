import Foundation
import IOKit.ps
import SystemConfiguration
import dnssd

/// System identification for this Mac: computer name, `.local` Bonjour address,
/// and laptop vs desktop form factor. Pure macOS queries with no `UserDefaults`
/// or UI state.
public enum HostSystemInfo {
    /// Bonjour service type both apps agree on (also in each app's
    /// `NSBonjourServices`, for local network privacy).
    public static let serviceType = "_glassact._udp"

    /// "Alex's MacBook Pro" — what people call this Mac.
    public static var computerName: String {
        (SCDynamicStoreCopyComputerName(nil, nil) as String?) ?? Host.current().localizedName ?? "This Mac"
    }

    /// "Alexs-MacBook-Pro.local" — the address a viewer dials.
    public static var localAddress: String {
        if let name = SCDynamicStoreCopyLocalHostName(nil) as String?, !name.isEmpty {
            return "\(name).local"
        }
        return ProcessInfo.processInfo.hostName
    }

    /// Laptops have an internal battery; viewers pick the matching symbol.
    public static var isLaptop: Bool {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let list = IOPSCopyPowerSourcesList(info)?.takeRetainedValue() as? [CFTypeRef] else { return false }
        return list.contains { source in
            let desc = IOPSGetPowerSourceDescription(info, source)?.takeUnretainedValue() as? [String: Any]
            return desc?[kIOPSTypeKey] as? String == kIOPSInternalBatteryType
        }
    }
}

/// Registers `_glassact._udp` for the control port (main thread). Separate from
/// the QUIC listener on purpose: advertising never touches the transport.
public final class NearbyAdvertiser {
    private var ref: DNSServiceRef?

    public init() {}

    deinit {
        stop()
    }

    public var isAdvertising: Bool { ref != nil }

    public func start(port: UInt16,
                      localAddress: String = HostSystemInfo.localAddress,
                      isLaptop: Bool = HostSystemInfo.isLaptop) {
        guard ref == nil else { return }
        // TXT: where to dial (the service name is the computer name, which
        // isn't an address) and what kind of Mac to draw.
        var txt: [UInt8] = []
        for entry in ["host=\(localAddress)", "port=\(port)",
                      "kind=\(isLaptop ? "laptop" : "desktop")", "v=1"] {
            let bytes = Array(entry.utf8.prefix(255))
            txt.append(UInt8(bytes.count))
            txt += bytes
        }
        var newRef: DNSServiceRef?
        let err = txt.withUnsafeBytes { buf in
            DNSServiceRegister(&newRef, 0, 0, nil, HostSystemInfo.serviceType, nil, nil,
                               port.bigEndian, UInt16(buf.count), buf.baseAddress, nil, nil)
        }
        guard err == kDNSServiceErr_NoError, let newRef else { return }
        DNSServiceSetDispatchQueue(newRef, .main)
        ref = newRef
    }

    public func stop() {
        if let ref { DNSServiceRefDeallocate(ref) }
        ref = nil
    }
}
