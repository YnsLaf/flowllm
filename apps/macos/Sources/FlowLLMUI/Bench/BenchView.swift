import SwiftUI

struct BenchView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        HStack(alignment: .top, spacing: Space.md) {
            VStack(alignment: .leading, spacing: Space.md) {
                PageHeader(title: "Bench", subtitle: "Runs after you confirm. The server may download the model. Tokens and repeats are optional.")
                MaterialCard {
                    VStack(alignment: .leading, spacing: Space.md) {
                        modelField(title: "Model", text: $model.benchModel)
                        HStack(spacing: Space.md) {
                            labeled("Tokens", text: $model.benchTokens, prompt: "Server default")
                            labeled("Repeats", text: $model.benchRepeats, prompt: "Server default")
                        }
                    }
                }
                AccentButton(
                    title: "Run benchmark",
                    systemImage: "play.fill",
                    enabled: !model.benchModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ) {
                    model.askBench()
                }
                Spacer(minLength: 0)
            }
            .frame(width: 420)
            results
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(Space.lg)
    }

    private var results: some View {
        VStack(alignment: .leading, spacing: Space.md) {
            if model.toolKind == .bench, let session = model.toolJob {
                JobConsole(session: session) { Task { await model.cancelTool() } }
                if let result = session.result, let report = StoredReport.decode(result, fallback: "bench") {
                    ReportSummary(report: report)
                }
            }
            comparison
            if model.toolKind != .bench || model.toolJob == nil {
                emptyResults
            }
        }
    }

    private var emptyResults: some View {
        MaterialCard {
            VStack(alignment: .leading, spacing: Space.sm) {
                Text("Results")
                    .font(.system(size: 18, weight: .semibold))
                Text("A chart appears when the job returns a numeric series. Nothing is drawn from memory.")
                    .font(.system(size: 14))
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, minHeight: 220, alignment: .topLeading)
        }
    }

    private var comparison: some View {
        let rows = comparisonRows
        return MaterialCard {
            VStack(alignment: .leading, spacing: Space.sm) {
                Text("Stored comparison")
                    .font(.system(size: 15, weight: .semibold))
                if rows.isEmpty {
                    Text("llama.cpp, MLX, and Ollama numbers show up here only when a stored report contains them. This screen does not invent a comparison.")
                        .font(.system(size: 14))
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(rows, id: \.path) { leaf in
                        HStack {
                            Text(Reading.title(for: leaf.path))
                                .font(.system(size: 13))
                                .foregroundStyle(.secondary)
                            Spacer()
                            Text(Reading.value(path: leaf.path, spelling: leaf.spelling, number: leaf.value))
                                .font(.system(size: 14, weight: .semibold))
                        }
                    }
                }
            }
        }
    }

    private var comparisonRows: [NumberLeaf] {
        model.reports.flatMap(\.scalars).filter { leaf in
            let path = leaf.path.lowercased()
            return path.contains("llama") || path.contains("ollama") || path.contains("mlx") || path.contains("tok")
        }
    }
}

struct SelfTestView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        HStack(alignment: .top, spacing: Space.md) {
            VStack(alignment: .leading, spacing: Space.md) {
                PageHeader(title: "Self-test", subtitle: "Quick, decode, or the big suite. Big can download. You confirm before it starts.")
                MaterialCard {
                    VStack(alignment: .leading, spacing: Space.md) {
                        Text("Mode")
                            .font(.system(size: 13, weight: .semibold))
                        Picker("Mode", selection: $model.selftestMode) {
                            Text("Quick").tag("quick")
                            Text("Decode").tag("decode")
                            Text("Big").tag("big")
                        }
                        .pickerStyle(.segmented)
                        .controlSize(.large)
                        if model.selftestMode == "big" {
                            Text("Suite")
                                .font(.system(size: 13, weight: .semibold))
                            Picker("Suite", selection: $model.selftestSize) {
                                Text("14B").tag("14b")
                                Text("32B").tag("32b")
                                Text("MoE").tag("moe")
                            }
                            .pickerStyle(.segmented)
                            .controlSize(.large)
                            Text("14B is the 8.99 GB GGUF, 32B is 19.85 GB, MoE is 18.56 GB GGUF plus 17.2 GB MLX. Those sizes are the terminal write-up, not a live resolve.")
                                .font(.system(size: 12))
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                AccentButton(title: "Run self-test", systemImage: "play.fill") {
                    model.askSelfTest()
                }
                Spacer(minLength: 0)
            }
            .frame(width: 440)
            VStack(alignment: .leading, spacing: Space.md) {
                if model.toolKind == .selftest, let session = model.toolJob {
                    JobConsole(session: session) { Task { await model.cancelTool() } }
                } else {
                    MaterialCard {
                        VStack(alignment: .leading, spacing: Space.sm) {
                            Text("Progress")
                                .font(.system(size: 18, weight: .semibold))
                            Text("The log and the byte ring appear here once the job is running.")
                                .font(.system(size: 14))
                                .foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity, minHeight: 240, alignment: .topLeading)
                    }
                }
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(Space.lg)
    }
}

struct TuneView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        HStack(alignment: .top, spacing: Space.md) {
            VStack(alignment: .leading, spacing: Space.md) {
                PageHeader(title: "Tune", subtitle: "Sends the model you pick. A missing download waits for confirmation.")
                MaterialCard {
                    modelField(title: "Model", text: $model.tuneModel)
                }
                AccentButton(
                    title: "Tune",
                    systemImage: "play.fill",
                    enabled: !model.tuneModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ) {
                    model.askTune()
                }
                Spacer(minLength: 0)
            }
            .frame(width: 440)
            VStack {
                if model.toolKind == .tune, let session = model.toolJob {
                    JobConsole(session: session) { Task { await model.cancelTool() } }
                } else {
                    MaterialCard {
                        VStack(alignment: .leading, spacing: Space.sm) {
                            Text("Progress")
                                .font(.system(size: 18, weight: .semibold))
                            Text("Tune output shows up in this pane.")
                                .font(.system(size: 14))
                                .foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity, minHeight: 240, alignment: .topLeading)
                    }
                }
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity)
        }
        .padding(Space.lg)
    }
}

func modelField(title: String, text: Binding<String>) -> some View {
    ModelField(title: title, text: text)
}

private struct ModelField: View {
    var title: String
    @Binding var text: String
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: Space.xs) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
            if model.catalog.local.isEmpty {
                TextField("Path or repo id", text: $text)
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.large)
            } else {
                Picker(title, selection: $text) {
                    Text("Choose a model").tag("")
                    ForEach(model.catalog.local) { item in
                        Text(ModelTitle.line(name: item.pickerTitle, quant: item.quant)).tag(item.ref)
                    }
                }
                .pickerStyle(.menu)
                .controlSize(.large)
                TextField("Or a path or repo id", text: $text)
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.large)
            }
        }
    }
}

private func labeled(_ title: String, text: Binding<String>, prompt: String) -> some View {
    VStack(alignment: .leading, spacing: Space.xs) {
        Text(title)
            .font(.system(size: 13, weight: .semibold))
        TextField(prompt, text: text)
            .textFieldStyle(.roundedBorder)
            .controlSize(.large)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
}
