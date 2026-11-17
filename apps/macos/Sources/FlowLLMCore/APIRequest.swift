import Foundation

enum ClientError: Error, Equatable, LocalizedError {
    case notConfirmed
    case status(Int, String)
    case decoding(String)
    case transport(String)

    var errorDescription: String? {
        switch self {
        case .notConfirmed:
            "The download was not confirmed."
        case .status(let code, let message):
            message.isEmpty ? "The server returned \(code)." : message
        case .decoding(let message):
            message
        case .transport(let message):
            message
        }
    }
}

/// A request the app is willing to send.
///
/// `download` refuses to build a body unless `confirmed` is true. The check
/// lives here, next to the bytes that go on the wire, so a view cannot skip it.
struct APIRequest: Equatable, Sendable {
    /// A named query item. A tuple is not `Equatable` in this compiler, and the request is compared in tests.
    struct Query: Equatable, Sendable {
        var name: String
        var value: String
    }

    var method: String
    var path: String
    var query: [Query]
    var body: Data?
    var stream: Bool

    static func health() -> APIRequest {
        APIRequest(method: "GET", path: "v1/health", query: [], body: nil, stream: false)
    }

    static func system() -> APIRequest {
        APIRequest(method: "GET", path: "v1/system", query: [], body: nil, stream: false)
    }

    static func models() -> APIRequest {
        APIRequest(method: "GET", path: "v1/models", query: [], body: nil, stream: false)
    }

    static func resolve(id: String) -> APIRequest {
        APIRequest(method: "GET", path: "v1/models/resolve", query: [Query(name: "id", value: id)], body: nil, stream: false)
    }

    static func download(id: String, confirmed: Bool, prepare: PrepareChoice) throws -> APIRequest {
        guard confirmed else { throw ClientError.notConfirmed }
        var fields: [(String, JSONText)] = [
            ("id", .string(id)),
            ("confirmed", .bool(true)),
            ("prepare", .bool(prepare != .none)),
        ]
        if let quant = prepare.quant {
            fields.append(("quant", .string(quant)))
        }
        return APIRequest(method: "POST", path: "v1/models/download", query: [], body: JSONWriting.object(fields), stream: false)
    }

    static func prepare(id: String?, path: String?, quant: String) -> APIRequest {
        var fields: [(String, JSONText)] = []
        if let path, !path.isEmpty {
            fields.append(("path", .string(path)))
        } else if let id, !id.isEmpty {
            fields.append(("id", .string(id)))
        }
        fields.append(("quant", .string(quant)))
        return APIRequest(method: "POST", path: "v1/models/prepare", query: [], body: JSONWriting.object(fields), stream: false)
    }

    static func chat(_ request: ChatRequest) -> APIRequest {
        var fields: [(String, JSONText)] = [
            ("model", .string(request.model)),
            ("messages", .array(request.messages.map { turn in
                .object([
                    JSONText.Field(key: "role", value: .string(turn.role)),
                    JSONText.Field(key: "content", value: .string(turn.content)),
                ])
            })),
            ("max_tokens", .number(spelling: String(request.maxTokens), value: Double(request.maxTokens))),
            ("temperature", .number(spelling: Self.temperature(request.temperature), value: request.temperature)),
        ]
        if let backend = request.backend, !backend.isEmpty {
            fields.append(("backend", .string(backend)))
        }
        return APIRequest(method: "POST", path: "v1/chat", query: [], body: JSONWriting.object(fields), stream: true)
    }

    static func cancelChat(id: String) -> APIRequest {
        let body = JSONWriting.object([("chat_id", .string(id))])
        return APIRequest(method: "POST", path: "v1/chat/cancel", query: [], body: body, stream: false)
    }

    static func listChats() -> APIRequest {
        APIRequest(method: "GET", path: "v1/chats", query: [], body: nil, stream: false)
    }

    static func createChat(title: String, model: String) -> APIRequest {
        let body = JSONWriting.object([
            ("title", .string(title)),
            ("model", .string(model)),
            ("messages", .array([])),
        ])
        return APIRequest(method: "POST", path: "v1/chats", query: [], body: body, stream: false)
    }

    static func updateChat(_ chat: Conversation) -> APIRequest {
        let messages = chat.messages.map { turn in
            JSONText.object([
                JSONText.Field(key: "role", value: .string(turn.role)),
                JSONText.Field(key: "content", value: .string(turn.content)),
            ])
        }
        let body = JSONWriting.object([
            ("title", .string(chat.title)),
            ("model", .string(chat.model)),
            ("messages", .array(messages)),
        ])
        return APIRequest(method: "PATCH", path: "v1/chats/\(PathEncoding.component(chat.id))", query: [], body: body, stream: false)
    }

    static func deleteChat(id: String) -> APIRequest {
        APIRequest(method: "DELETE", path: "v1/chats/\(PathEncoding.component(id))", query: [], body: nil, stream: false)
    }

    static func selftest(mode: String, size: String?) -> APIRequest {
        var fields: [(String, JSONText)] = [("mode", .string(mode))]
        if mode == "big", let size, !size.isEmpty {
            fields.append(("size", .string(size)))
        }
        return APIRequest(method: "POST", path: "v1/selftest", query: [], body: JSONWriting.object(fields), stream: false)
    }

    static func tune(model: String) -> APIRequest {
        let body = JSONWriting.object([("model", .string(model))])
        return APIRequest(method: "POST", path: "v1/tune", query: [], body: body, stream: false)
    }

    static func bench(model: String, tokens: Int?, repeats: Int?) -> APIRequest {
        var fields: [(String, JSONText)] = [("model", .string(model))]
        if let tokens {
            fields.append(("tokens", .number(spelling: String(tokens), value: Double(tokens))))
        }
        if let repeats {
            fields.append(("repeats", .number(spelling: String(repeats), value: Double(repeats))))
        }
        return APIRequest(method: "POST", path: "v1/bench", query: [], body: JSONWriting.object(fields), stream: false)
    }

    static func images(prompt: String, steps: Int, size: Int) -> APIRequest {
        let body = JSONWriting.object([
            ("prompt", .string(prompt)),
            ("steps", .number(spelling: String(steps), value: Double(steps))),
            ("size", .number(spelling: String(size), value: Double(size))),
        ])
        return APIRequest(method: "POST", path: "v1/images", query: [], body: body, stream: false)
    }

    static func jobEvents(id: String) -> APIRequest {
        APIRequest(method: "GET", path: "v1/jobs/\(PathEncoding.component(id))/events", query: [], body: nil, stream: true)
    }

    static func cancelJob(id: String) -> APIRequest {
        APIRequest(method: "POST", path: "v1/jobs/\(PathEncoding.component(id))/cancel", query: [], body: nil, stream: false)
    }

    static func reports() -> APIRequest {
        APIRequest(method: "GET", path: "v1/reports", query: [], body: nil, stream: false)
    }

    func url(base: URL) -> URL? {
        guard var components = URLComponents(url: base, resolvingAgainstBaseURL: false) else { return nil }
        let basePath = components.path.hasSuffix("/") ? String(components.path.dropLast()) : components.path
        components.path = basePath + "/" + path
        if !query.isEmpty {
            components.queryItems = query.map { URLQueryItem(name: $0.name, value: $0.value) }
        }
        return components.url
    }

    func urlRequest(base: URL, token: String) throws -> URLRequest {
        guard let url = url(base: base) else {
            throw ClientError.transport("The server address could not be built.")
        }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.httpBody = body
        // An event stream can sit quiet while a model loads. The idle timeout
        // has to outlast that, or a healthy job looks like a dropped connection.
        request.timeoutInterval = stream ? 3600 : 60
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        request.setValue(stream ? "text/event-stream" : "application/json", forHTTPHeaderField: "Accept")
        if body != nil {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        return request
    }

    /// Temperature is a request, not a measurement. Trim binary noise so the
    /// body does not grow a tail of zeros.
    private static func temperature(_ value: Double) -> String {
        var text = String(format: "%.4f", value)
        while text.contains("."), text.last == "0" { text.removeLast() }
        if text.last == "." { text.removeLast() }
        return text
    }
}

enum PathEncoding {
    static func component(_ value: String) -> String {
        var allowed = CharacterSet.urlPathAllowed
        allowed.remove(charactersIn: "/")
        return value.addingPercentEncoding(withAllowedCharacters: allowed) ?? value
    }
}
