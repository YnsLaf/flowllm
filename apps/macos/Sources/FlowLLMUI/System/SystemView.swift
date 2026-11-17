import FlowLLMCore
import SwiftUI

struct SystemView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Space.lg) {
                Text("System")
                    .font(.system(size: 20, weight: .semibold))
                grid
                backends
                engine
            }
            .padding(Space.lg)
            .frame(maxWidth: 760, alignment: .leading)
        }
    }

    private var grid: some View {
        VStack(alignment: .leading, spacing: Space.xs) {
            row("Chip", model.system.chip ?? "—")
            row("Memory", memory)
            row("Swap used", model.system.swapUsed.map { ByteFormat.string(from: $0) } ?? "—")
            row("Memory pressure", model.system.memoryPressure ?? "—")
            row("Thermal", model.system.thermal ?? "—")
            row("Disk free", model.system.diskFree.map { ByteFormat.string(from: $0) } ?? "—")
            row("Engine", model.version.isEmpty ? "—" : model.version)
        }
        .padding(Space.md)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Color.primary.opacity(0.08), lineWidth: 1))
    }

    private var memory: String {
        switch (model.system.memoryFree, model.system.memoryTotal) {
        case let (free?, total?):
            "\(ByteFormat.string(from: free)) free / \(ByteFormat.string(from: total))"
        case let (nil, total?):
            ByteFormat.string(from: total)
        default:
            "—"
        }
    }

    private func row(_ title: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(title)
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
                .frame(width: 140, alignment: .leading)
            Text(value)
                .font(.system(size: 13, design: .monospaced))
                .textSelection(.enabled)
        }
    }

    private var backends: some View {
        VStack(alignment: .leading, spacing: Space.xs) {
            Text("Backends")
                .font(.system(size: 13, weight: .semibold))
            if model.system.backends.isEmpty {
                Text("The server has not reported backends.")
                    .font(.system(size: 13))
                    .foregroundStyle(.tertiary)
            } else {
                ForEach(model.system.backends) { backend in
                    HStack(alignment: .firstTextBaseline, spacing: Space.sm) {
                        Text(backend.id)
                            .font(.system(size: 13, weight: .medium))
                            .frame(width: 120, alignment: .leading)
                        Text(state(backend))
                            .font(.system(size: 13))
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }

    private func state(_ backend: BackendStatus) -> String {
        switch backend.available {
        case true:
            "available"
        case false:
            backend.reason ?? "unavailable"
        case nil:
            backend.reason ?? "—"
        }
    }

    private var engine: some View {
        VStack(alignment: .leading, spacing: Space.xs) {
            Text("Engine")
                .font(.system(size: 13, weight: .semibold))
            Text(model.commandLine)
                .font(.system(size: 12, design: .monospaced))
                .textSelection(.enabled)
            if let error = model.engineError {
                Text(error)
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.warn)
                    .textSelection(.enabled)
            }
            Button("Restart engine") { model.restartEngine() }
            if !model.engineLog.isEmpty {
                Text(model.engineLog.suffix(12).joined(separator: "\n"))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}
