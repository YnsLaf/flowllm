import Foundation

/// Turns stored report paths and machine probes into labels a person can read.
/// The underlying JSON is unchanged.
enum Reading {
    static func title(for path: String) -> String {
        var parts = path.split(separator: ".").map(String.init)
        if parts.first == "numbers" { parts.removeFirst() }
        if parts.first == "environment" { parts.removeFirst() }
        let leaf = parts.last ?? path
        var words = leaf.replacingOccurrences(of: "_", with: " ")
        if words.hasSuffix(" bytes") {
            words.removeLast(" bytes".count)
        }
        let cleaned = words.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.isEmpty { return path }
        return cleaned.prefix(1).uppercased() + cleaned.dropFirst()
    }

    static func value(path: String, spelling: String, number: Double) -> String {
        let folded = path.lowercased()
        if folded.contains("bytes"), number >= 0, number < Double(Int64.max) {
            return ByteFormat.string(from: Int64(number.rounded()))
        }
        if folded.contains("tok") {
            return String(format: "%.1f tok/s", number)
        }
        return spelling
    }

    static func headline(model: String, id: String) -> String {
        let named = model.trimmingCharacters(in: .whitespacesAndNewlines)
        if !named.isEmpty, !named.contains("/") { return named }
        let source = named.isEmpty ? id : named
        let file = URL(fileURLWithPath: source).deletingPathExtension().lastPathComponent
        if file.isEmpty || file == "/" { return "Report" }
        return file.replacingOccurrences(of: "_", with: " ")
    }

    static func when(_ raw: String, fallbackID: String = "") -> String {
        for candidate in [raw, fallbackID] {
            if let date = parse(candidate) {
                return format(date)
            }
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed.contains("/") { return "" }
        if trimmed.count > 32 { return "" }
        return trimmed
    }

    static func pressure(_ raw: String?) -> (label: String, level: Level)? {
        guard let raw else { return nil }
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { return nil }
        let folded = text.lowercased()
        if folded.contains("critical") || folded.contains("urgent") {
            return ("Critical", .bad)
        }
        if folded.contains("warning") || folded.contains("warn") {
            return ("Warning", .warn)
        }
        if let percent = freePercent(text) {
            let level: Level = percent < 15 ? .bad : (percent < 35 ? .warn : .ok)
            return ("\(percent)% free", level)
        }
        if folded == "normal" || folded == "nominal" || folded == "ok" {
            return ("Normal", .ok)
        }
        if text.count < 24, !text.contains("\n"), !text.contains("{") {
            return (text, .neutral)
        }
        return ("Reported", .neutral)
    }

    /// The sysctl value, without the source string. The scale stays the sensor's.
    static func thermal(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { return nil }
        if let data = text.data(using: .utf8),
           let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let value = object["value"] as? Int {
                return "Level \(value)"
            }
            if let value = object["value"] as? Double {
                return "Level \(Int(value))"
            }
            return "Reported"
        }
        if text.count < 32, !text.contains("\n") { return text }
        return "Reported"
    }

    enum Level {
        case ok, warn, bad, neutral
    }

    private static func freePercent(_ text: String) -> Int? {
        let pattern = #"free percentage:\s*(\d+)\s*%"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else { return nil }
        let range = NSRange(text.startIndex..., in: text)
        guard let match = regex.firstMatch(in: text, range: range),
              let slice = Range(match.range(at: 1), in: text) else { return nil }
        return Int(text[slice])
    }

    private static func parse(_ raw: String) -> Date? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return nil }
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = iso.date(from: trimmed) { return date }
        iso.formatOptions = [.withInternetDateTime]
        if let date = iso.date(from: trimmed) { return date }
        let stamp = #"(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})"#
        guard let regex = try? NSRegularExpression(pattern: stamp),
              let match = regex.firstMatch(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed)),
              match.numberOfRanges == 7 else { return nil }
        func part(_ index: Int) -> Int {
            guard let range = Range(match.range(at: index), in: trimmed) else { return 0 }
            return Int(trimmed[range]) ?? 0
        }
        var parts = DateComponents()
        parts.year = part(1)
        parts.month = part(2)
        parts.day = part(3)
        parts.hour = part(4)
        parts.minute = part(5)
        parts.second = part(6)
        parts.timeZone = TimeZone(identifier: "UTC")
        return Calendar(identifier: .gregorian).date(from: parts)
    }

    private static func format(_ date: Date) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "MMM d, HH:mm"
        return formatter.string(from: date)
    }
}
