import Darwin
import Foundation

struct ReadyInfo: Equatable, Sendable {
    var port: Int
    var version: String
}

enum EngineError: Error, Equatable, LocalizedError {
    case missingPython(String)
    case closedBeforeReady
    case timedOut
    case failed(String)

    var errorDescription: String? {
        switch self {
        case .missingPython(let path):
            "Python is not at \(path). The app looks for ~/FlowLLM/repo/.venv/bin/python and does not install one."
        case .closedBeforeReady:
            "The engine closed before it printed its port."
        case .timedOut:
            "The engine did not print its port."
        case .failed(let message):
            message
        }
    }
}

enum ServeCommand {
    /// `python -m flowllm serve --port 0 --token <t>`.
    /// `--fake-engine` is only added when Settings asks for it.
    static func arguments(token: String, fakeEngine: Bool) -> [String] {
        var args = ["-m", "flowllm", "serve", "--no-banner", "--port", "0", "--token", token]
        if fakeEngine { args.append("--fake-engine") }
        return args
    }

    static func display(python: String, fakeEngine: Bool) -> String {
        var parts = [python, "-m", "flowllm", "serve", "--no-banner", "--port", "0", "--token", "<redacted>"]
        if fakeEngine { parts.append("--fake-engine") }
        return parts.joined(separator: " ")
    }
}

enum Token {
    static func make() -> String {
        var bytes = [UInt8](repeating: 0, count: 32)
        for index in bytes.indices {
            bytes[index] = UInt8.random(in: .min ... .max)
        }
        return bytes.map { String(format: "%02x", $0) }.joined()
    }
}

enum RestartPolicy {
    static let maxAttempts = 5

    /// 0.5s, 1s, 2s, 4s, 8s. Attempt numbers start at 1.
    static func delayNanoseconds(attempt: Int) -> UInt64 {
        let step = min(max(attempt, 1), 5)
        let seconds = 0.25 * pow(2.0, Double(step))
        return UInt64(seconds * 1_000_000_000)
    }
}

/// The pid the quit path can signal without hopping through the actor.
/// `applicationWillTerminate` is synchronous, and a Task would not be
/// guaranteed to run before the process is torn down.
public final class EngineHandle: @unchecked Sendable {
    public static let shared = EngineHandle()

    private let lock = NSLock()
    private var pid: pid_t = 0
    private var terminated = false

    /// Clears the quit flag. Called only when the app is deliberately starting
    /// the engine. A pid that arrives after quit is signalled and not stored,
    /// so a launch that loses the race cannot outlive the app.
    func prepareForLaunch() {
        lock.lock()
        terminated = false
        pid = 0
        lock.unlock()
    }

    func setPID(_ pid: pid_t) {
        lock.lock()
        if terminated {
            lock.unlock()
            if pid > 0 { kill(pid, SIGTERM) }
            return
        }
        self.pid = pid
        lock.unlock()
    }

    public func terminate() {
        lock.lock()
        terminated = true
        let pid = self.pid
        self.pid = 0
        lock.unlock()
        if pid > 0 {
            kill(pid, SIGTERM)
        }
    }

    var isShuttingDown: Bool {
        lock.lock()
        defer { lock.unlock() }
        return terminated
    }
}

struct EngineSession: Equatable, Sendable {
    var baseURL: URL
    var token: String
    var version: String
    var python: String
    var fakeEngine: Bool
}

enum EngineEvent: Sendable {
    case ready(EngineSession)
    case log(String)
    case failed(String)
}

enum ReadyLine {
    static func parse(_ line: String) -> ReadyInfo? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.first == "{", let json = try? JSONText.parse(trimmed) else { return nil }
        guard let port = json.int64("port"), port > 0, port < 65536 else { return nil }
        let version = json.string("version") ?? json.numberSpelling("version") ?? ""
        return ReadyInfo(port: Int(port), version: version)
    }

    static func read(from handle: FileHandle, timeoutSeconds: Double) async throws -> ReadyInfo {
        let box = ReadyBox(handle: handle)
        return try await withCheckedThrowingContinuation { continuation in
            box.begin(continuation, timeout: timeoutSeconds)
            handle.readabilityHandler = { current in
                let data = current.availableData
                if data.isEmpty {
                    current.readabilityHandler = nil
                    box.finish(.failure(EngineError.closedBeforeReady))
                    return
                }
                if let ready = box.append(data) {
                    current.readabilityHandler = nil
                    box.finish(.success(ready))
                }
            }
        }
    }
}

/// Collects stdout until the ready line, from a readability callback.
private final class ReadyBox: @unchecked Sendable {
    private let lock = NSLock()
    private let handle: FileHandle
    private var buffer = Data()
    private var continuation: CheckedContinuation<ReadyInfo, Error>?
    private var timeout: DispatchWorkItem?

    init(handle: FileHandle) {
        self.handle = handle
    }

    func begin(_ continuation: CheckedContinuation<ReadyInfo, Error>, timeout seconds: Double) {
        lock.lock()
        self.continuation = continuation
        lock.unlock()
        let work = DispatchWorkItem { [weak self] in
            self?.handle.readabilityHandler = nil
            self?.finish(.failure(EngineError.timedOut))
        }
        lock.lock()
        self.timeout = work
        lock.unlock()
        DispatchQueue.global().asyncAfter(deadline: .now() + seconds, execute: work)
    }

    func append(_ data: Data) -> ReadyInfo? {
        lock.lock()
        buffer.append(data)
        while let newline = buffer.firstIndex(of: 10) {
            let lineData = buffer.prefix(upTo: newline)
            buffer.removeSubrange(...newline)
            let line = String(data: lineData, encoding: .utf8) ?? ""
            if let ready = ReadyLine.parse(line) {
                lock.unlock()
                return ready
            }
        }
        if buffer.count > 64_000 { buffer.removeAll(keepingCapacity: true) }
        lock.unlock()
        return nil
    }

    func finish(_ result: Result<ReadyInfo, Error>) {
        lock.lock()
        let continuation = self.continuation
        self.continuation = nil
        timeout?.cancel()
        timeout = nil
        lock.unlock()
        continuation?.resume(with: result)
    }
}

actor EngineSupervisor {
    private var process: Process?
    /// Held open for the life of the child. `flowllm serve` exits when stdin
    /// reaches EOF, so `/dev/null` would shut it down as soon as it started.
    private var input: Pipe?
    private var ready = false
    private var attempt = 0
    private var watch: Task<Void, Never>?
    private let eventsStream: AsyncStream<EngineEvent>
    private let sink: AsyncStream<EngineEvent>.Continuation
    private let handle = EngineHandle.shared

    init() {
        let pair = AsyncStream<EngineEvent>.makeStream()
        eventsStream = pair.stream
        sink = pair.continuation
    }

    func events() -> AsyncStream<EngineEvent> {
        eventsStream
    }

    func start(python: URL, fakeEngine: Bool, modelsPath: String) async {
        attempt = 0
        handle.prepareForLaunch()
        do {
            try await launch(python: python, fakeEngine: fakeEngine, modelsPath: modelsPath)
        } catch {
            sink.yield(.failed(error.localizedDescription))
        }
    }

    func stop() {
        ready = false
        watch?.cancel()
        watch = nil
        try? input?.fileHandleForWriting.close()
        input = nil
        handle.terminate()
        process?.terminate()
        process = nil
    }

    private func launch(python: URL, fakeEngine: Bool, modelsPath: String) async throws {
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            throw EngineError.missingPython(python.path)
        }
        ready = false
        let token = Token.make()
        let process = Process()
        process.executableURL = python
        process.arguments = ServeCommand.arguments(token: token, fakeEngine: fakeEngine)
        var environment = ProcessInfo.processInfo.environment
        let folder = (modelsPath as NSString).expandingTildeInPath
        if !folder.isEmpty {
            environment["FLOWLLM_MODELS"] = folder
        }
        process.environment = environment
        let output = Pipe()
        let errors = Pipe()
        process.standardOutput = output
        process.standardError = errors
        let input = Pipe()
        process.standardInput = input
        self.input = input
        do {
            try process.run()
        } catch {
            throw EngineError.failed(error.localizedDescription)
        }
        self.process = process
        handle.setPID(process.processIdentifier)
        drain(errors.fileHandleForReading)
        let info: ReadyInfo
        do {
            info = try await ReadyLine.read(from: output.fileHandleForReading, timeoutSeconds: 30)
        } catch {
            process.terminate()
            handle.setPID(0)
            throw error
        }
        // The ready line has been consumed. Keep reading so the pipe cannot fill.
        drain(output.fileHandleForReading)
        ready = true
        attempt = 0
        let session = EngineSession(
            baseURL: URL(string: "http://127.0.0.1:\(info.port)")!,
            token: token,
            version: info.version,
            python: python.path,
            fakeEngine: fakeEngine
        )
        sink.yield(.ready(session))
        watch(process, python: python, fakeEngine: fakeEngine, modelsPath: modelsPath)
    }

    private func drain(_ handle: FileHandle) {
        // The continuation is Sendable; the callback is not on the actor.
        let sink = self.sink
        handle.readabilityHandler = { current in
            let data = current.availableData
            if data.isEmpty {
                current.readabilityHandler = nil
                return
            }
            let text = String(data: data, encoding: .utf8) ?? ""
            for line in text.split(separator: "\n", omittingEmptySubsequences: true) {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    sink.yield(.log(String(trimmed)))
                }
            }
        }
    }

    private func watch(_ process: Process, python: URL, fakeEngine: Bool, modelsPath: String) {
        watch?.cancel()
        watch = Task {
            while !Task.isCancelled {
                if handle.isShuttingDown {
                    return
                }
                if !process.isRunning {
                    let status = process.terminationStatus
                    await self.exited(status: status, python: python, fakeEngine: fakeEngine, modelsPath: modelsPath)
                    return
                }
                try? await Task.sleep(nanoseconds: 200_000_000)
            }
        }
    }

    private func exited(status: Int32, python: URL, fakeEngine: Bool, modelsPath: String) async {
        guard ready, !handle.isShuttingDown else { return }
        ready = false
        attempt += 1
        if attempt > RestartPolicy.maxAttempts {
            sink.yield(.failed("The engine stopped (status \(status)) and was not restarted."))
            return
        }
        sink.yield(.log("The engine stopped. Starting it again."))
        try? await Task.sleep(nanoseconds: RestartPolicy.delayNanoseconds(attempt: attempt))
        guard !handle.isShuttingDown else { return }
        do {
            try await launch(python: python, fakeEngine: fakeEngine, modelsPath: modelsPath)
        } catch {
            sink.yield(.failed(error.localizedDescription))
        }
    }
}
