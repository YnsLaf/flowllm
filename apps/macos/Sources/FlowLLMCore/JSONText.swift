import Foundation

/// JSON that remembers how each number was spelled.
///
/// Reports and download sizes are shown from these spellings. A `Double`
/// round-trip would turn a stored `30.607` into a different decimal, and the
/// reports screen is required to show the figure that was written down.
enum JSONText: Equatable, Sendable {
    case null
    case bool(Bool)
    case number(spelling: String, value: Double)
    case string(String)
    case array([JSONText])
    case object([Field])

    struct Field: Equatable, Sendable {
        var key: String
        var value: JSONText
    }

    struct ParseError: Error, Equatable, CustomStringConvertible {
        var message: String
        var description: String { message }
    }

    static func parse(_ data: Data) throws -> JSONText {
        guard let text = String(data: data, encoding: .utf8) else {
            throw ParseError(message: "The response was not UTF-8.")
        }
        return try parse(text)
    }

    static func parse(_ text: String) throws -> JSONText {
        var parser = Parser(text)
        let value = try parser.parseValue()
        parser.skip()
        guard parser.done else {
            throw ParseError(message: "Unexpected characters after the JSON value.")
        }
        return value
    }

    func key(_ name: String) -> JSONText? {
        guard case .object(let fields) = self else { return nil }
        return fields.first { $0.key == name }?.value
    }

    func string(_ name: String) -> String? {
        key(name)?.stringValue
    }

    func bool(_ name: String) -> Bool? {
        key(name)?.boolValue
    }

    func int64(_ name: String) -> Int64? {
        key(name)?.int64Value
    }

    func double(_ name: String) -> Double? {
        key(name)?.doubleValue
    }

    /// The characters the file used for this number, when the field is a number.
    func numberSpelling(_ name: String) -> String? {
        key(name)?.numberSpelling
    }

    var stringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    var boolValue: Bool? {
        if case .bool(let value) = self { return value }
        return nil
    }

    var doubleValue: Double? {
        if case .number(_, let value) = self { return value }
        return nil
    }

    var numberSpelling: String? {
        if case .number(let spelling, _) = self { return spelling }
        return nil
    }

    /// Integers keep the exact spelling. A fractional number is only accepted
    /// when it is a whole number inside `Int64`, so a size cannot be rounded
    /// into existence.
    var int64Value: Int64? {
        guard case .number(let spelling, let value) = self else { return nil }
        let digits = spelling.filter { $0 != "+" }
        if !digits.contains("."), !digits.contains("e"), !digits.contains("E"), let exact = Int64(spelling) {
            return exact
        }
        guard value.isFinite, value >= Double(Int64.min), value <= Double(Int64.max), value.rounded() == value else {
            return nil
        }
        return Int64(value)
    }

    func serialized() -> String {
        write(pretty: false, indent: 0)
    }

    func pretty() -> String {
        write(pretty: true, indent: 0)
    }

    private func write(pretty: Bool, indent: Int) -> String {
        switch self {
        case .null:
            return "null"
        case .bool(let value):
            return value ? "true" : "false"
        case .number(let spelling, _):
            return spelling
        case .string(let value):
            return JSONWriting.escape(value)
        case .array(let values):
            if values.isEmpty { return "[]" }
            if !pretty { return "[" + values.map { $0.write(pretty: false, indent: 0) }.joined(separator: ",") + "]" }
            let pad = String(repeating: "  ", count: indent + 1)
            let end = String(repeating: "  ", count: indent)
            let body = values.map { pad + $0.write(pretty: true, indent: indent + 1) }.joined(separator: ",\n")
            return "[\n" + body + "\n" + end + "]"
        case .object(let fields):
            if fields.isEmpty { return "{}" }
            let parts = fields.map { field in
                let rendered = JSONWriting.escape(field.key) + (pretty ? ": " : ":") + field.value.write(pretty: pretty, indent: indent + 1)
                return rendered
            }
            if !pretty { return "{" + parts.joined(separator: ",") + "}" }
            let pad = String(repeating: "  ", count: indent + 1)
            let end = String(repeating: "  ", count: indent)
            return "{\n" + parts.map { pad + $0 }.joined(separator: ",\n") + "\n" + end + "}"
        }
    }
}

enum JSONWriting {
    static func object(_ fields: [(String, JSONText)]) -> Data {
        let text = JSONText.object(fields.map { JSONText.Field(key: $0.0, value: $0.1) }).serialized()
        return Data(text.utf8)
    }

    static func escape(_ value: String) -> String {
        var out = "\""
        for scalar in value.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            default:
                if scalar.value < 0x20 {
                    out += String(format: "\\u%04x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        out += "\""
        return out
    }
}

private struct Parser {
    let characters: [Character]
    var index = 0

    init(_ text: String) {
        characters = Array(text)
    }

    var done: Bool { index >= characters.count }

    mutating func parseValue() throws -> JSONText {
        skip()
        guard let character = peek() else {
            throw JSONText.ParseError(message: "The response ended before a JSON value.")
        }
        switch character {
        case "n": return try literal("null", .null)
        case "t": return try literal("true", .bool(true))
        case "f": return try literal("false", .bool(false))
        case "\"": return .string(try parseString())
        case "[": return try parseArray()
        case "{": return try parseObject()
        case "-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9":
            return try parseNumber()
        default:
            throw JSONText.ParseError(message: "Unexpected character in the JSON.")
        }
    }

    mutating func parseObject() throws -> JSONText {
        try consume("{")
        skip()
        var fields: [JSONText.Field] = []
        if peek() == "}" {
            index += 1
            return .object(fields)
        }
        while true {
            skip()
            let key = try parseString()
            skip()
            try consume(":")
            let value = try parseValue()
            fields.append(JSONText.Field(key: key, value: value))
            skip()
            if peek() == "," {
                index += 1
                continue
            }
            try consume("}")
            return .object(fields)
        }
    }

    mutating func parseArray() throws -> JSONText {
        try consume("[")
        skip()
        var values: [JSONText] = []
        if peek() == "]" {
            index += 1
            return .array(values)
        }
        while true {
            values.append(try parseValue())
            skip()
            if peek() == "," {
                index += 1
                continue
            }
            try consume("]")
            return .array(values)
        }
    }

    mutating func parseNumber() throws -> JSONText {
        let start = index
        if peek() == "-" { index += 1 }
        guard let first = peek(), first.isNumber else {
            throw JSONText.ParseError(message: "A number was incomplete.")
        }
        if first == "0" {
            index += 1
        } else {
            while let next = peek(), next.isNumber { index += 1 }
        }
        if peek() == "." {
            index += 1
            guard let digit = peek(), digit.isNumber else {
                throw JSONText.ParseError(message: "A number was missing its fraction.")
            }
            while let next = peek(), next.isNumber { index += 1 }
        }
        if peek() == "e" || peek() == "E" {
            index += 1
            if peek() == "+" || peek() == "-" { index += 1 }
            guard let digit = peek(), digit.isNumber else {
                throw JSONText.ParseError(message: "A number was missing its exponent.")
            }
            while let next = peek(), next.isNumber { index += 1 }
        }
        let spelling = String(characters[start..<index])
        guard let value = Double(spelling) else {
            throw JSONText.ParseError(message: "A number could not be read.")
        }
        return .number(spelling: spelling, value: value)
    }

    mutating func parseString() throws -> String {
        try consume("\"")
        var out = ""
        while let character = peek() {
            if character == "\"" {
                index += 1
                return out
            }
            if character == "\\" {
                index += 1
                guard let escaped = peek() else {
                    throw JSONText.ParseError(message: "A string ended in the middle of an escape.")
                }
                index += 1
                switch escaped {
                case "\"": out.append("\"")
                case "\\": out.append("\\")
                case "/": out.append("/")
                case "b": out.append("\u{08}")
                case "f": out.append("\u{0C}")
                case "n": out.append("\n")
                case "r": out.append("\r")
                case "t": out.append("\t")
                case "u":
                    let scalar = try parseUnicodeEscape()
                    out.unicodeScalars.append(scalar)
                default:
                    throw JSONText.ParseError(message: "Unknown string escape.")
                }
                continue
            }
            if character.unicodeScalars.contains(where: { $0.value < 0x20 }) {
                throw JSONText.ParseError(message: "A string contained a raw control character.")
            }
            out.append(character)
            index += 1
        }
        throw JSONText.ParseError(message: "A string was not closed.")
    }

    mutating func parseUnicodeEscape() throws -> Unicode.Scalar {
        let unit = try hex4()
        if let scalar = Unicode.Scalar(unit) { return scalar }
        throw JSONText.ParseError(message: "A string escape was not a character.")
    }

    mutating func hex4() throws -> UInt32 {
        var value: UInt32 = 0
        for _ in 0..<4 {
            guard let character = peek() else {
                throw JSONText.ParseError(message: "A string escape was cut short.")
            }
            index += 1
            guard let digit = character.hexDigitValue else {
                throw JSONText.ParseError(message: "A string escape was not hexadecimal.")
            }
            value = value * 16 + UInt32(digit)
        }
        return value
    }

    mutating func literal(_ word: String, _ value: JSONText) throws -> JSONText {
        for expected in word {
            guard peek() == expected else {
                throw JSONText.ParseError(message: "Expected \(word).")
            }
            index += 1
        }
        return value
    }

    mutating func consume(_ expected: Character) throws {
        guard peek() == expected else {
            throw JSONText.ParseError(message: "Expected \(expected).")
        }
        index += 1
    }

    func peek() -> Character? {
        done ? nil : characters[index]
    }

    mutating func skip() {
        while let character = peek(), character == " " || character == "\n" || character == "\r" || character == "\t" {
            index += 1
        }
    }
}
