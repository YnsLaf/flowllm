import Foundation

/// Server-Sent Events, one JSON object per `data:` line.
///
/// The contract is line oriented. A blank line is not required before the
/// payload is used, because a token should not wait for a separator the
/// server may never send. Comment lines (starting with `:`) are ignored.
enum SSEParser {
    static func payload(from line: String) -> String? {
        var text = line
        if text.hasSuffix("\r") { text.removeLast() }
        let trimmed = text.drop { $0 == " " || $0 == "\t" }
        guard trimmed.hasPrefix("data:") else { return nil }
        var payload = trimmed.dropFirst(5)
        if payload.first == " " { payload = payload.dropFirst() }
        let value = String(payload)
        return value.isEmpty ? nil : value
    }

    static func payloads(in block: String) -> [String] {
        block.split(separator: "\n", omittingEmptySubsequences: false).compactMap { payload(from: String($0)) }
    }
}
