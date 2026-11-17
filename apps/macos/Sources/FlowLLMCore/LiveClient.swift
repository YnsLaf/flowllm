import Foundation

protocol FlowLLMClient: Sendable {
    func health() async throws -> Health
    func system() async throws -> SystemSnapshot
    func models() async throws -> ModelCatalog
    func resolve(id: String) async throws -> RegistryModel
    func download(id: String, confirmed: Bool, prepare: PrepareChoice) async throws -> Job
    func prepare(id: String?, path: String?, quant: String) async throws -> Job
    func chat(_ request: ChatRequest) -> AsyncThrowingStream<ChatEvent, Error>
    func cancelChat(id: String) async throws
    func listChats() async throws -> [Conversation]
    func createChat(title: String, model: String) async throws -> Conversation
    func updateChat(_ chat: Conversation) async throws -> Conversation
    func deleteChat(id: String) async throws
    func selftest(mode: String, size: String?) async throws -> Job
    func tune(model: String) async throws -> Job
    func bench(model: String, tokens: Int?, repeats: Int?) async throws -> Job
    func generateImage(prompt: String, steps: Int, size: Int) async throws -> Job
    func jobEvents(id: String) -> AsyncThrowingStream<JobEvent, Error>
    func cancelJob(id: String) async throws
    func reports() async throws -> [StoredReport]
}

final class LiveClient: FlowLLMClient, Sendable {
    let baseURL: URL
    let token: String
    let session: URLSession

    init(baseURL: URL, token: String, session: URLSession = .shared) {
        self.baseURL = baseURL
        self.token = token
        self.session = session
    }

    func health() async throws -> Health {
        Health.decode(try await perform(.health()))
    }

    func system() async throws -> SystemSnapshot {
        SystemSnapshot.decode(try await perform(.system()))
    }

    func models() async throws -> ModelCatalog {
        ModelCatalog.decode(try await perform(.models()))
    }

    func resolve(id: String) async throws -> RegistryModel {
        try RegistryModel.decode(try await perform(.resolve(id: id)))
    }

    func download(id: String, confirmed: Bool, prepare: PrepareChoice) async throws -> Job {
        // `APIRequest.download` throws before a URLSession exists when the
        // sheet has not been confirmed. This method does not catch that.
        try Job.decode(try await perform(.download(id: id, confirmed: confirmed, prepare: prepare)))
    }

    func prepare(id: String?, path: String?, quant: String) async throws -> Job {
        try Job.decode(try await perform(.prepare(id: id, path: path, quant: quant)))
    }

    func chat(_ request: ChatRequest) -> AsyncThrowingStream<ChatEvent, Error> {
        stream(.chat(request)) { line in
            ChatEvent.decode(line: line)
        }
    }

    func cancelChat(id: String) async throws {
        _ = try await perform(.cancelChat(id: id))
    }

    func listChats() async throws -> [Conversation] {
        Conversation.list(from: try await perform(.listChats()))
    }

    func createChat(title: String, model: String) async throws -> Conversation {
        let json = try await perform(.createChat(title: title, model: model))
        guard let chat = Conversation.decode(json) else {
            throw ClientError.decoding("The server did not return a chat.")
        }
        return chat
    }

    func updateChat(_ chat: Conversation) async throws -> Conversation {
        let json = try await perform(.updateChat(chat))
        return Conversation.decode(json) ?? chat
    }

    func deleteChat(id: String) async throws {
        _ = try await perform(.deleteChat(id: id))
    }

    func selftest(mode: String, size: String?) async throws -> Job {
        try Job.decode(try await perform(.selftest(mode: mode, size: size)))
    }

    func tune(model: String) async throws -> Job {
        try Job.decode(try await perform(.tune(model: model)))
    }

    func bench(model: String, tokens: Int?, repeats: Int?) async throws -> Job {
        try Job.decode(try await perform(.bench(model: model, tokens: tokens, repeats: repeats)))
    }

    func generateImage(prompt: String, steps: Int, size: Int) async throws -> Job {
        try Job.decode(try await perform(.images(prompt: prompt, steps: steps, size: size)))
    }

    func jobEvents(id: String) -> AsyncThrowingStream<JobEvent, Error> {
        stream(.jobEvents(id: id)) { line in
            JobEvent.decode(line: line).map { [$0] } ?? []
        }
    }

    func cancelJob(id: String) async throws {
        _ = try await perform(.cancelJob(id: id))
    }

    func reports() async throws -> [StoredReport] {
        StoredReport.list(from: try await perform(.reports()))
    }

    private func perform(_ request: APIRequest) async throws -> JSONText {
        let urlRequest = try request.urlRequest(base: baseURL, token: token)
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: urlRequest)
        } catch {
            throw ClientError.transport(error.localizedDescription)
        }
        try Self.check(response, data: data)
        if data.isEmpty { return .null }
        do {
            return try JSONText.parse(data)
        } catch {
            throw ClientError.decoding("The server's response was not JSON.")
        }
    }

    private func stream<Event: Sendable>(
        _ request: APIRequest,
        decode: @escaping @Sendable (String) -> [Event]
    ) -> AsyncThrowingStream<Event, Error> {
        let urlRequest: URLRequest
        do {
            urlRequest = try request.urlRequest(base: baseURL, token: token)
        } catch {
            return AsyncThrowingStream { continuation in
                continuation.finish(throwing: error)
            }
        }
        let session = self.session
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let (bytes, response) = try await session.bytes(for: urlRequest)
                    if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                        throw ClientError.status(http.statusCode, HTTPURLResponse.localizedString(forStatusCode: http.statusCode))
                    }
                    if let http = response as? HTTPURLResponse,
                       let chatID = http.value(forHTTPHeaderField: "X-Chat-Id") ?? http.value(forHTTPHeaderField: "X-Chat-ID") {
                        for event in decode("data: {\"type\":\"meta\",\"chat_id\":\(JSONWriting.escape(chatID))}") {
                            continuation.yield(event)
                        }
                    }
                    var buffer = Data()
                    for try await byte in bytes {
                        if Task.isCancelled { break }
                        if byte == 10 {
                            if let line = String(data: buffer, encoding: .utf8) {
                                for event in decode(line) {
                                    continuation.yield(event)
                                }
                            }
                            buffer.removeAll(keepingCapacity: true)
                        } else if byte != 13 {
                            buffer.append(byte)
                        }
                    }
                    if !buffer.isEmpty, let line = String(data: buffer, encoding: .utf8) {
                        for event in decode(line) {
                            continuation.yield(event)
                        }
                    }
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish()
                } catch let error as ClientError {
                    continuation.finish(throwing: error)
                } catch {
                    continuation.finish(throwing: ClientError.transport(error.localizedDescription))
                }
            }
            continuation.onTermination = { @Sendable _ in
                task.cancel()
            }
        }
    }

    private static func check(_ response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse else {
            throw ClientError.status(-1, "The server did not answer.")
        }
        guard (200..<300).contains(http.statusCode) else {
            throw ClientError.status(http.statusCode, errorMessage(data: data, status: http.statusCode))
        }
    }

    private static func errorMessage(data: Data, status: Int) -> String {
        if let json = try? JSONText.parse(data),
           let message = json.string("message") ?? json.string("error") ?? json.string("detail") {
            return message
        }
        if let text = String(data: data, encoding: .utf8) {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty, trimmed.count < 600 { return trimmed }
        }
        return HTTPURLResponse.localizedString(forStatusCode: status)
    }
}

/// Empty answers for tests that only care about a request never leaving the process.
struct MockClient: FlowLLMClient {
    func health() async throws -> Health { Health(ok: true, version: "") }
    func system() async throws -> SystemSnapshot { .empty }
    func models() async throws -> ModelCatalog { .empty }
    func resolve(id: String) async throws -> RegistryModel {
        throw ClientError.decoding("The mock has no registry.")
    }
    func download(id: String, confirmed: Bool, prepare: PrepareChoice) async throws -> Job {
        _ = try APIRequest.download(id: id, confirmed: confirmed, prepare: prepare)
        return Job(id: "mock")
    }
    func prepare(id: String?, path: String?, quant: String) async throws -> Job { Job(id: "mock") }
    func chat(_ request: ChatRequest) -> AsyncThrowingStream<ChatEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
    func cancelChat(id: String) async throws {}
    func listChats() async throws -> [Conversation] { [] }
    func createChat(title: String, model: String) async throws -> Conversation {
        Conversation(id: "mock", title: title, model: model, messages: [], created: "", updated: "")
    }
    func updateChat(_ chat: Conversation) async throws -> Conversation { chat }
    func deleteChat(id: String) async throws {}
    func selftest(mode: String, size: String?) async throws -> Job { Job(id: "mock") }
    func tune(model: String) async throws -> Job { Job(id: "mock") }
    func bench(model: String, tokens: Int?, repeats: Int?) async throws -> Job { Job(id: "mock") }
    func generateImage(prompt: String, steps: Int, size: Int) async throws -> Job { Job(id: "mock") }
    func jobEvents(id: String) -> AsyncThrowingStream<JobEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
    func cancelJob(id: String) async throws {}
    func reports() async throws -> [StoredReport] { [] }
}
