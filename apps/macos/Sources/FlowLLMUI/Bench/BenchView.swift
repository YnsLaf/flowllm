import Charts
import SwiftUI

struct BenchView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                modelField(title: "Model", text: $model.benchModel)
                TextField("Tokens", text: $model.benchTokens, prompt: Text("Server default"))
                TextField("Repeats", text: $model.benchRepeats, prompt: Text("Server default"))
            } header: {
                Text("Benchmark")
            } footer: {
                Text("Runs after you confirm. The server may download the model. Blank token and repeat fields keep the server defaults.")
            }
            Section {
                Button("Run benchmark") { model.askBench() }
                    .primaryAction()
                    .disabled(model.benchModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            Section("Results") {
                PlaceholderChart()
                if model.toolKind == .bench, let result = model.toolJob?.result, let report = StoredReport.decode(result, fallback: "bench") {
                    ReportBody(report: report)
                }
            }
            if model.toolKind == .bench, let session = model.toolJob {
                Section("Progress") {
                    JobConsole(session: session) { Task { await model.cancelTool() } }
                    if let result = session.result, let report = StoredReport.decode(result, fallback: "bench") {
                        ReportBody(report: report)
                    }
                }
            }
            Section {
                let rows = comparisonRows
                if rows.isEmpty {
                    Text("A comparison with llama.cpp, MLX, or Ollama appears only when a stored report contains those numbers.")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(rows) { leaf in
                        LabeledContent(Reading.title(for: leaf.path)) {
                            Text(Reading.value(path: leaf.path, spelling: leaf.spelling, number: leaf.value))
                        }
                    }
                }
            } header: {
                Text("Stored comparison")
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .navigationTitle("Bench")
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
        Form {
            Section {
                Picker("Mode", selection: $model.selftestMode) {
                    Text("Quick").tag("quick")
                    Text("Decode").tag("decode")
                    Text("Big").tag("big")
                }
                if model.selftestMode == "big" {
                    Picker("Suite", selection: $model.selftestSize) {
                        Text("14B").tag("14b")
                        Text("32B").tag("32b")
                        Text("MoE").tag("moe")
                    }
                }
            } header: {
                Text("Self-test")
            } footer: {
                Text("Big can download. 14B is the 8.99 GB GGUF, 32B is 19.85 GB, and MoE is 18.56 GB GGUF plus 17.2 GB MLX. Those sizes are the terminal write-up, not a live resolve.")
            }
            Section {
                Button("Run self-test") { model.askSelfTest() }
                    .primaryAction()
            }
            if model.toolKind == .selftest, let session = model.toolJob {
                Section("Progress") {
                    JobConsole(session: session) { Task { await model.cancelTool() } }
                }
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
        .navigationTitle("Self-test")
    }
}

struct TuneView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                modelField(title: "Model", text: $model.tuneModel)
            } footer: {
                Text("Sends the model you pick. A missing download waits for confirmation.")
            }
            Section {
                Button("Tune") { model.askTune() }
                    .primaryAction()
                    .disabled(model.tuneModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            Section("Results") {
                PlaceholderChart()
            }
            if model.toolKind == .tune, let session = model.toolJob {
                Section("Progress") {
                    JobConsole(session: session) { Task { await model.cancelTool() } }
                }
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .navigationTitle("Tune")
    }
}

private struct ModelField: View {
    var title: String
    @Binding var text: String
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: Space.xs) {
            if !model.catalog.local.isEmpty {
                Picker(title, selection: $text) {
                    Text("Choose a model").tag("")
                    ForEach(model.catalog.local) { item in
                        Text(ModelTitle.line(name: item.pickerTitle, quant: item.quant)).tag(item.ref)
                    }
                }
            }
            TextField("Path or repo id", text: $text)
        }
    }
}

private func modelField(title: String, text: Binding<String>) -> some View {
    ModelField(title: title, text: text)
}

/// Empty axes. A real series replaces this after a job returns numbers.
struct PlaceholderChart: View {
    var body: some View {
        Chart {
            PointMark(x: .value("Run", 0), y: .value("tok/s", 0))
                .opacity(0)
        }
        .chartXScale(domain: 0...4)
        .chartYScale(domain: 0...40)
        .chartXAxisLabel("Run")
        .chartYAxisLabel("tok/s")
        .frame(maxWidth: .infinity)
        .frame(height: 200)
        .overlay {
            Text("No results yet")
                .foregroundStyle(.secondary)
        }
    }
}
