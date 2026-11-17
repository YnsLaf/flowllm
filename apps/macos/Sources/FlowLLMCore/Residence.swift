import Foundation

/// Whether a model stays in memory or is streamed from disk.
///
/// The server's own word wins. When it does not say, the size is compared
/// with the Mac's total memory from `/v1/system`: a model larger than the
/// machine's RAM is the case flowllm streams, and one that fits can stay
/// resident. Missing numbers stay `.unknown` rather than a guess.
enum Residence: String, Equatable, Sendable {
    case resident
    case streamed
    case unknown

    var title: String {
        switch self {
        case .resident: "Fits in RAM"
        case .streamed: "Streams from disk"
        case .unknown: "Unknown"
        }
    }

    var detail: String {
        switch self {
        case .resident: "Fits in this Mac's memory."
        case .streamed: "Larger than this Mac's memory, so layers stream from disk."
        case .unknown: "The server did not say, and a size or a memory total is missing."
        }
    }

    static func resolve(reported: String?, byteSize: Int64?, memoryTotal: Int64?) -> Residence {
        if let reported = normalize(reported) {
            return reported
        }
        guard let byteSize, byteSize >= 0, let memoryTotal, memoryTotal > 0 else {
            return .unknown
        }
        return byteSize <= memoryTotal ? .resident : .streamed
    }

    /// Only the words the engine already uses. Anything else is left unknown
    /// so a new status string is not silently relabelled.
    static func normalize(_ raw: String?) -> Residence? {
        guard let raw else { return nil }
        let folded = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if folded.isEmpty { return nil }
        if folded.contains("stream") || folded == "disk" { return .streamed }
        if folded.contains("resident") || folded == "ram" || folded == "memory" || folded == "pinned" || folded == "fits" {
            return .resident
        }
        return nil
    }
}
