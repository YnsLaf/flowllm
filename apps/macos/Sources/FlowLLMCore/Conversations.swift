import Foundation

struct ChatTurn: Equatable, Sendable, Identifiable {
    var id: String
    var role: String
    var content: String
}

struct Conversation: Equatable, Sendable, Identifiable {
    var id: String
    var title: String
    var model: String
    var messages: [ChatTurn]
    var created: String
    var updated: String

    var displayTitle: String {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "Untitled" : trimmed
    }

    static func list(from json: JSONText) -> [Conversation] {
        let values: [JSONText]
        if case .array(let items) = json {
            values = items
        } else if case .array(let items) = json.key("chats") ?? json.key("conversations") {
            values = items
        } else {
            values = []
        }
        return values.enumerated().compactMap { decode($1, index: $0) }
    }

    static func decode(_ json: JSONText, index: Int = 0) -> Conversation? {
        guard let id = JSONFields.text(json, names: ["id", "chat_id"]) else { return nil }
        let messages: [ChatTurn]
        if case .array(let values) = json.key("messages") {
            messages = values.enumerated().compactMap { ChatTurn.decode($1, index: $0) }
        } else {
            messages = []
        }
        return Conversation(
            id: id,
            title: json.string("title") ?? "",
            model: json.string("model") ?? "",
            messages: messages,
            created: JSONFields.text(json, names: ["created", "created_at"]) ?? "",
            updated: JSONFields.text(json, names: ["updated", "updated_at"]) ?? ""
        )
    }
}

extension ChatTurn {
    static func decode(_ json: JSONText, index: Int) -> ChatTurn? {
        let role = json.string("role") ?? "user"
        let content = json.string("content") ?? json.string("text") ?? ""
        let id = json.string("id") ?? "row-\(index)"
        return ChatTurn(id: id, role: role, content: content)
    }
}

struct ChatStats: Equatable, Sendable {
    var tokPerS: Double?
    var backend: String?
    var layersResident: Int?
    var layersStreamed: Int?
    var prefetchHitRate: Double?
    var memoryFree: Int64?
    var fake: Bool

    static let empty = ChatStats(
        tokPerS: nil,
        backend: nil,
        layersResident: nil,
        layersStreamed: nil,
        prefetchHitRate: nil,
        memoryFree: nil,
        fake: false
    )
}

struct PhaseState: Equatable, Sendable {
    var name: String
    var progress: Double?
}

enum ChatEvent: Equatable, Sendable {
    case token(String)
    case stats(ChatStats)
    case phase(PhaseState)
    case meta(chatID: String)
    case done
    case error(String)

    static func decode(line: String) -> [ChatEvent] {
        guard let payload = SSEParser.payload(from: line) else { return [] }
        guard let json = try? JSONText.parse(payload) else { return [] }
        return decode(json)
    }

    static func decode(_ json: JSONText) -> [ChatEvent] {
        var events: [ChatEvent] = []
        if let chatID = JSONFields.text(json, names: ["chat_id", "chatId"]) {
            events.append(.meta(chatID: chatID))
        }
        switch json.string("type") {
        case "token":
            let text = json.string("text") ?? json.string("delta") ?? ""
            if !text.isEmpty { events.append(.token(text)) }
        case "stats":
            events.append(.stats(stats(json)))
        case "phase":
            let name = json.string("name") ?? ""
            if !name.isEmpty {
                events.append(.phase(PhaseState(name: name, progress: json.double("progress"))))
            }
        case "done":
            events.append(.done)
        case "error":
            events.append(.error(json.string("message") ?? json.string("error") ?? "The engine reported an error."))
        default:
            break
        }
        return events
    }

    private static func stats(_ json: JSONText) -> ChatStats {
        let source = json.key("stats") ?? json
        return ChatStats(
            tokPerS: source.double("tok_per_s") ?? source.double("tokens_per_second") ?? source.double("tokPerS"),
            backend: source.string("backend"),
            layersResident: int(source, names: ["layers_resident", "layersResident"]),
            layersStreamed: int(source, names: ["layers_streamed", "layersStreamed"]),
            prefetchHitRate: source.double("prefetch_hit_rate") ?? source.double("prefetchHitRate"),
            memoryFree: source.int64("memory_free") ?? source.int64("memory_free_bytes") ?? source.int64("memoryFree"),
            fake: source.bool("fake") ?? false
        )
    }

    private static func int(_ json: JSONText, names: [String]) -> Int? {
        for name in names {
            if let value = json.int64(name) { return Int(value) }
        }
        return nil
    }
}

struct Job: Equatable, Sendable {
    var id: String

    static func decode(_ json: JSONText) throws -> Job {
        let root = json.key("job") ?? json
        guard let id = JSONFields.text(root, names: ["id", "job_id", "job"]) else {
            throw ClientError.decoding("The job id was missing.")
        }
        return Job(id: id)
    }
}

struct JobProgress: Equatable, Sendable {
    var fraction: Double?
    var label: String?
    var bytesDone: Int64?
    var bytesTotal: Int64?
    var bytesPerSecond: Double?
}

enum JobEvent: Equatable, Sendable {
    case progress(JobProgress)
    case log(String)
    case result(JSONText)
    case done
    case error(String)

    static func decode(line: String) -> JobEvent? {
        guard let payload = SSEParser.payload(from: line), let json = try? JSONText.parse(payload) else {
            return nil
        }
        return decode(json)
    }

    static func decode(_ json: JSONText) -> JobEvent? {
        switch json.string("type") {
        case "progress":
            return .progress(JobProgress(
                fraction: json.double("fraction") ?? json.double("progress"),
                label: json.string("label") ?? json.string("message"),
                bytesDone: json.int64("bytes_done") ?? json.int64("bytesDone"),
                bytesTotal: json.int64("bytes_total") ?? json.int64("bytesTotal"),
                bytesPerSecond: json.double("speed") ?? json.double("bytes_per_second") ?? json.double("bytesPerSecond")
            ))
        case "log":
            return .log(json.string("line") ?? json.string("text") ?? json.string("message") ?? "")
        case "result":
            return .result(json.key("result") ?? json)
        case "done":
            return .done
        case "error":
            return .error(json.string("message") ?? json.string("error") ?? "The job failed.")
        default:
            return nil
        }
    }
}

struct ChatRequest: Equatable, Sendable {
    var model: String
    var messages: [ChatTurn]
    var maxTokens: Int
    var temperature: Double
    var backend: String?
}
