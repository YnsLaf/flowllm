import SwiftUI

struct SystemView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            Section("Memory") {
                if let total = model.system.memoryTotal, let free = model.system.memoryFree, free <= total, total > 0 {
                    let used = total - free
                    LabeledContent("Used", value: ByteFormat.string(from: used))
                    LabeledContent("Free", value: ByteFormat.string(from: free))
                    LabeledContent("Total", value: ByteFormat.string(from: total))
                    ProgressView(value: Double(used) / Double(total))
                } else if let total = model.system.memoryTotal {
                    LabeledContent("Total", value: ByteFormat.string(from: total))
                    Text("Free memory was not reported.")
                        .foregroundStyle(.secondary)
                } else {
                    Text("Not reported")
                        .foregroundStyle(.secondary)
                }
            }
            Section("This Mac") {
                LabeledContent("Chip", value: Known.text(model.system.chip) ?? "Not reported")
                LabeledContent("Memory pressure", value: Reading.pressure(model.system.memoryPressure)?.label ?? "Not reported")
                LabeledContent("Swap used", value: model.system.swapUsed.map { ByteFormat.string(from: $0) } ?? "Not reported")
                LabeledContent("Disk free", value: model.system.diskFree.map { ByteFormat.string(from: $0) } ?? "Not reported")
                LabeledContent("Thermal", value: Reading.thermal(model.system.thermal) ?? "Not reported")
                LabeledContent("Engine", value: model.version.isEmpty ? phaseWord : model.version)
            }
            Section {
                Text("Disk is free space only. The server does not report the volume size, so there is no percentage.")
                    .foregroundStyle(.secondary)
                Text("Thermal is the sensor level, not a named state.")
                    .foregroundStyle(.secondary)
            }
            Section("Backends") {
                if model.system.backends.isEmpty {
                    Text("The server has not reported backends.")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(model.system.backends) { backend in
                        LabeledContent(backend.id, value: state(backend))
                    }
                }
            }
            Section("Engine command") {
                Text(model.commandLine.isEmpty ? "Not started." : model.commandLine)
                    .font(.callout.monospaced())
                    .textSelection(.enabled)
                if let error = Known.text(model.engineError) {
                    Text(error)
                        .foregroundStyle(.orange)
                }
                Button("Restart engine") { model.restartEngine() }
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
        .navigationTitle("System")
        .flowSubtitle("Figures come from the engine. A missing probe stays blank.")
    }

    private var phaseWord: String {
        switch model.phase {
        case .ready: "Running"
        case .starting: "Starting"
        case .failed, .stopped: "Not running"
        }
    }

    private func state(_ backend: BackendStatus) -> String {
        switch backend.available {
        case true: "Available"
        case false: backend.reason ?? "Unavailable"
        case nil: backend.reason ?? "Not reported"
        }
    }
}
