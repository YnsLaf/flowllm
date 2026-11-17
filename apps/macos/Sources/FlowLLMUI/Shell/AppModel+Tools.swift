import FlowLLMCore
import Foundation

extension AppModel {
    func askImage() {
        let message = """
        Image generation can download Qwen-Image when it is not already on this Mac. The project write-up records that model at 27.6 GB. This button sends the prompt, the step count, and the size. The server chooses the checkpoint.
        """
        pendingWarning = PendingWarning(
            id: "image",
            title: "Generate an image",
            message: message,
            confirm: "Start",
            kind: .image
        )
    }

    func askBench() {
        let model = benchModel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else { return }
        pendingWarning = PendingWarning(
            id: "bench",
            title: "Run a benchmark",
            message: downloadWarning(model: model, action: "The benchmark"),
            confirm: "Start",
            kind: .bench
        )
    }

    func askTune() {
        let model = tuneModel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else { return }
        pendingWarning = PendingWarning(
            id: "tune",
            title: "Tune",
            message: downloadWarning(model: model, action: "Tune"),
            confirm: "Start",
            kind: .tune
        )
    }

    func askSelfTest() {
        let extra: String
        if selftestMode == "big" {
            extra = " Mode big lets the server choose the suite. The terminal suites are an 8.99 GB GGUF (14B), a 19.85 GB GGUF (32B), and an 18.56 GB GGUF plus 17.2 GB of MLX weights (MoE)."
        } else {
            extra = " The server did not report a download size for this mode."
        }
        pendingWarning = PendingWarning(
            id: "selftest",
            title: "Self-test (\(selftestMode))",
            message: "This starts self-test mode \(selftestMode). It can download a model when the server does not already have it." + extra,
            confirm: "Start",
            kind: .selftest
        )
    }

    func confirmWarning() async {
        guard let warning = pendingWarning else { return }
        pendingWarning = nil
        switch warning.kind {
        case .image:
            await runTool(kind: .image, title: "Image") {
                try await $0.generateImage(prompt: self.imagePrompt, steps: self.imageSteps, size: self.imageSize)
            }
        case .bench:
            let tokens = Int(benchTokens)
            let repeats = Int(benchRepeats)
            await runTool(kind: .bench, title: "Bench") {
                try await $0.bench(model: self.benchModel, tokens: tokens, repeats: repeats)
            }
        case .tune:
            await runTool(kind: .tune, title: "Tune") {
                try await $0.tune(model: self.tuneModel)
            }
        case .selftest:
            await runTool(kind: .selftest, title: "Self-test") {
                try await $0.selftest(mode: self.selftestMode, size: self.selftestMode == "big" ? self.selftestSize : nil)
            }
        case .prepare(let path, let quant):
            await runPrepare(path: path, quant: quant)
        }
    }

    private func downloadWarning(model: String, action: String) -> String {
        if isOnDisk(model) {
            return "\(action) measures \(model). It is already on this Mac, so this does not download it."
        }
        return "\(action) can download \(model) if it is not on this Mac. The server reports the size when the model is resolved from the library. Starting from here does not show a separate size."
    }

    private func isOnDisk(_ model: String) -> Bool {
        if catalog.local.contains(where: { $0.path == model || $0.name == model }) { return true }
        if model.hasPrefix("/"), FileManager.default.fileExists(atPath: model) { return true }
        return false
    }

    private func runTool(kind: ToolKind, title: String, start: @escaping (any FlowLLMClient) async throws -> Job) async {
        guard let client else { return }
        guard toolTask == nil else {
            libraryError = "A job is already running."
            return
        }
        let session = JobSession(title: title)
        toolJob = session
        toolKind = kind
        toolTask = Task {
            do {
                let job = try await start(client)
                session.jobID = job.id
                _ = try await self.consume(job: job.id, session: session)
                session.finished = true
                if kind == .bench || kind == .selftest || kind == .tune {
                    await self.refreshReports()
                }
            } catch is CancellationError {
            } catch {
                session.error = error.localizedDescription
                session.finished = true
            }
            self.toolTask = nil
        }
    }

    func cancelTool() async {
        toolTask?.cancel()
        if let client, let id = toolJob?.jobID {
            try? await client.cancelJob(id: id)
        }
        toolJob?.finished = true
        toolJob?.error = "Cancelled."
        toolTask = nil
    }

    var imageData: Data? {
        guard let result = toolJob?.result, toolKind == .image else { return nil }
        let nested = result.key("result") ?? result
        let spelling = nested.string("png_base64") ?? nested.string("image_base64") ?? nested.string("base64")
            ?? result.string("png_base64") ?? result.string("image_base64")
        guard let spelling, let data = Data(base64Encoded: spelling) else { return nil }
        return data
    }

    var imagePath: String? {
        guard let result = toolJob?.result, toolKind == .image else { return nil }
        let nested = result.key("result") ?? result
        return JSONFields.text(nested, names: ["path", "image_path", "png", "file"])
            ?? JSONFields.text(result, names: ["path", "image_path", "png", "file"])
    }
}
