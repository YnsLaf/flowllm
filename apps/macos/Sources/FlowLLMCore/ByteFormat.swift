import Foundation

/// The same byte spelling the terminal uses (`flowllm/ui.py` `format_bytes`).
///
/// Speeds and sizes the app derives from a byte count use this, so a figure
/// on screen is the count the server sent, not a second measurement.
enum ByteFormat {
    static func string(from bytes: Int64) -> String {
        let sign = bytes < 0 ? "-" : ""
        var value = Double(abs(bytes))
        let units = ["B", "KB", "MB", "GB", "TB"]
        var unit = 0
        while value >= 1024, unit < units.count - 1 {
            value /= 1024
            unit += 1
        }
        if unit == 0 {
            return "\(sign)\(Int(value)) B"
        }
        return String(format: "%@%.1f %@", sign, value, units[unit])
    }
}

enum DisplayedBytes {
    /// A server spelling that already has a unit is kept. A bare integer is
    /// rendered with `ByteFormat`, which does not change the count.
    static func text(spelling: String?, bytes: Int64?) -> String {
        if let spelling, spelling.contains(where: { $0.isLetter }) {
            return spelling
        }
        if let bytes {
            return ByteFormat.string(from: bytes)
        }
        if let spelling, !spelling.isEmpty {
            return spelling
        }
        return "—"
    }
}

enum LiveNumber {
    /// One decimal is the display width of a live counter. The value itself
    /// is whatever the last stats event carried. Missing stays an em dash,
    /// never zero: zero would be a measurement the engine did not send.
    static func tokensPerSecond(_ value: Double?) -> String {
        guard let value, value.isFinite else { return "—" }
        return String(format: "%.1f tok/s", value)
    }

    static func decimal(_ value: Double?, digits: Int) -> String {
        guard let value, value.isFinite else { return "—" }
        return String(format: "%.\(digits)f", value)
    }

    static func count(_ value: Int?) -> String {
        guard let value else { return "—" }
        return String(value)
    }
}
