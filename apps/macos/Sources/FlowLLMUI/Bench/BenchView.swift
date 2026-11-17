import SwiftUI

struct BenchView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        ScrollView {
            VStack(alignment: .leading, spacing: Space.xl) {
                Text("Bench")
                    .font(.system(size: 20, weight: .semibold))
                Text("Self-test, tune, and bench. Each one asks before it starts, because the server may download a model.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                card("Self-test") {
                    Picker("Mode", selection: $model.selftestMode) {
                        Text("quick").tag("quick")
                        Text("decode").tag("decode")
                        Text("big").tag("big")
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 280)
                    if model.selftestMode == "big" {
                        Picker("Suite", selection: $model.selftestSize) {
                            Text("14b").tag("14b")
                            Text("32b").tag("32b")
                            Text("moe").tag("moe")
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 280)
                    }
                    Button("Run self-test") { model.askSelfTest() }
                }
                card("Tune") {
                    TextField("Model path or repo id", text: $model.tuneModel)
                        .textFieldStyle(.roundedBorder)
                    Button("Tune") { model.askTune() }
                        .disabled(model.tuneModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
                card("Benchmark") {
                    TextField("Model", text: $model.benchModel)
                        .textFieldStyle(.roundedBorder)
                    HStack(spacing: Space.sm) {
                        TextField("Tokens", text: $model.benchTokens)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 100)
                        TextField("Repeats", text: $model.benchRepeats)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 100)
                        Text("Left blank, the server uses its own defaults.")
                            .font(.system(size: 11))
                            .foregroundStyle(.tertiary)
                    }
                    Button("Run benchmark") { model.askBench() }
                        .disabled(model.benchModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
                if let session = model.toolJob, model.toolKind != .image {
                    JobConsole(session: session) { Task { await model.cancelTool() } }
                }
            }
            .padding(Space.lg)
            .frame(maxWidth: 720, alignment: .leading)
        }
    }

    private func card(_ title: String, @ViewBuilder content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: Space.sm) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
            content()
        }
        .padding(Space.md)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Color.primary.opacity(0.08), lineWidth: 1))
    }
}
