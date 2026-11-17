import SwiftUI

struct SystemView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Space.lg) {
                PageHeader(title: "System", subtitle: "Figures come from the engine. A missing probe stays blank.")
                memoryCard
                LazyVGrid(columns: [GridItem(.flexible(), spacing: Space.md), GridItem(.flexible(), spacing: Space.md)], spacing: Space.md) {
                    gauge("Chip", value: Known.text(model.system.chip) ?? "Not reported", detail: nil, fraction: nil, level: .neutral)
                    pressureCard
                    gauge(
                        "Swap used",
                        value: model.system.swapUsed.map { ByteFormat.string(from: $0) } ?? "Not reported",
                        detail: nil,
                        fraction: nil,
                        level: .neutral
                    )
                    diskCard
                    gauge(
                        "Thermal",
                        value: Reading.thermal(model.system.thermal) ?? "Not reported",
                        detail: "The number is the sensor's own level.",
                        fraction: nil,
                        level: .neutral
                    )
                    gauge(
                        "Engine",
                        value: model.version.isEmpty ? phaseWord : model.version,
                        detail: nil,
                        fraction: nil,
                        level: model.phase == .ready ? .ok : .neutral
                    )
                }
                backends
                engine
            }
            .padding(Space.lg)
            .frame(maxWidth: 980)
            .frame(maxWidth: .infinity, alignment: .center)
        }
    }

    private var memoryCard: some View {
        let total = model.system.memoryTotal
        let free = model.system.memoryFree
        let used: Int64? = {
            guard let total, let free, free <= total else { return nil }
            return total - free
        }()
        let fraction: Double? = {
            guard let total, total > 0, let used else { return nil }
            return Double(used) / Double(total)
        }()
        return MaterialCard {
            VStack(alignment: .leading, spacing: Space.sm) {
                Text("Memory")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.secondary)
                if let used, let total {
                    Text("\(ByteFormat.string(from: used)) used")
                        .font(.system(size: 28, weight: .semibold))
                    Text("\(ByteFormat.string(from: free ?? 0)) free of \(ByteFormat.string(from: total))")
                        .font(.system(size: 14))
                        .foregroundStyle(.secondary)
                } else if let total {
                    Text(ByteFormat.string(from: total))
                        .font(.system(size: 28, weight: .semibold))
                    Text("Free memory was not reported.")
                        .font(.system(size: 14))
                        .foregroundStyle(.secondary)
                } else {
                    Text("Not reported")
                        .font(.system(size: 28, weight: .semibold))
                }
                if let fraction {
                    GaugeBar(fraction: fraction, level: .ok)
                }
            }
        }
    }

    private var pressureCard: some View {
        let reading = Reading.pressure(model.system.memoryPressure)
        return gauge(
            "Memory pressure",
            value: reading?.label ?? "Not reported",
            detail: nil,
            fraction: nil,
            level: reading?.level ?? .neutral
        )
    }

    private var diskCard: some View {
        MaterialCard {
            VStack(alignment: .leading, spacing: Space.xs) {
                Text("Disk free")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.secondary)
                Text(model.system.diskFree.map { ByteFormat.string(from: $0) } ?? "Not reported")
                    .font(.system(size: 22, weight: .semibold))
                Text("The server reports free space, not the volume size, so this is not a percentage.")
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, minHeight: 96, alignment: .topLeading)
        }
    }

    private func gauge(_ title: String, value: String, detail: String?, fraction: Double?, level: Reading.Level) -> some View {
        MaterialCard {
            VStack(alignment: .leading, spacing: Space.xs) {
                Text(title)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.secondary)
                Text(value)
                    .font(.system(size: 22, weight: .semibold))
                    .foregroundStyle(tint(level))
                    .lineLimit(2)
                    .minimumScaleFactor(0.7)
                if let detail {
                    Text(detail)
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                }
                if let fraction {
                    GaugeBar(fraction: fraction, level: level)
                }
            }
            .frame(maxWidth: .infinity, minHeight: 96, alignment: .topLeading)
        }
    }

    private var phaseWord: String {
        switch model.phase {
        case .ready: "Running"
        case .starting: "Starting"
        case .failed, .stopped: "Not running"
        }
    }

    private func tint(_ level: Reading.Level) -> Color {
        switch level {
        case .ok: Theme.accent(scheme)
        case .warn: Theme.warn
        case .bad: Color.red
        case .neutral: Color.primary
        }
    }

    private var backends: some View {
        MaterialCard {
            VStack(alignment: .leading, spacing: Space.sm) {
                Text("Backends")
                    .font(.system(size: 15, weight: .semibold))
                if model.system.backends.isEmpty {
                    Text("The server has not reported backends.")
                        .font(.system(size: 14))
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(model.system.backends) { backend in
                        HStack {
                            Text(backend.id)
                                .font(.system(size: 14, weight: .medium))
                            Spacer()
                            Text(state(backend))
                                .font(.system(size: 14))
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
    }

    private func state(_ backend: BackendStatus) -> String {
        switch backend.available {
        case true: "Available"
        case false: backend.reason ?? "Unavailable"
        case nil: backend.reason ?? "Not reported"
        }
    }

    private var engine: some View {
        MaterialCard {
            VStack(alignment: .leading, spacing: Space.sm) {
                Text("Engine command")
                    .font(.system(size: 15, weight: .semibold))
                Text(model.commandLine.isEmpty ? "Not started." : model.commandLine)
                    .font(.system(size: 12, design: .monospaced))
                    .textSelection(.enabled)
                if let error = Known.text(model.engineError) {
                    Text(error)
                        .font(.system(size: 13))
                        .foregroundStyle(Theme.warn)
                }
                AccentButton(title: "Restart engine", systemImage: "arrow.clockwise") {
                    model.restartEngine()
                }
            }
        }
    }
}

struct GaugeBar: View {
    var fraction: Double
    var level: Reading.Level
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.primary.opacity(0.10))
                Capsule()
                    .fill(color)
                    .frame(width: geo.size.width * min(1, max(0, fraction)))
            }
        }
        .frame(height: 8)
    }

    private var color: Color {
        switch level {
        case .ok: Theme.accent(scheme)
        case .warn: Theme.warn
        case .bad: .red
        case .neutral: Theme.accent(scheme)
        }
    }
}
