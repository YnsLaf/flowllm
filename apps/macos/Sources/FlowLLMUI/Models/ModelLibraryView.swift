import FlowLLMCore
import SwiftUI

struct ModelLibraryView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme
    var focus: FocusState<FocusField?>.Binding

    var body: some View {
        @Bindable var model = model
        ScrollView {
            VStack(alignment: .leading, spacing: Space.lg) {
                header
                search
                if case .loading = model.lookup {
                    HStack(spacing: Space.sm) {
                        LogoProgressRing(fraction: nil, indeterminate: true)
                            .frame(width: 28, height: 28)
                        Text("Looking up \(model.lookupText)")
                            .font(.system(size: 13))
                            .foregroundStyle(.secondary)
                    }
                }
                if case .failed(let message) = model.lookup {
                    Text(message)
                        .font(.system(size: 13))
                        .foregroundStyle(Theme.warn)
                }
                if case .found(let resolved) = model.lookup {
                    resolvedCard(resolved)
                }
                usage
                localSection
                registrySection
                if let error = model.libraryError {
                    Text(error)
                        .font(.system(size: 12))
                        .foregroundStyle(Theme.warn)
                }
            }
            .padding(Space.lg)
            .frame(maxWidth: 980, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: Space.xxs) {
            Text("Models")
                .font(.system(size: 20, weight: .semibold))
            Text("A download starts only after you confirm the size and the path.")
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
        }
    }

    private var search: some View {
        @Bindable var model = model
        return HStack(spacing: Space.xs) {
            Image(systemName: "magnifyingglass")
                .foregroundStyle(.secondary)
            TextField("Hugging Face repo id", text: $model.lookupText)
                .textFieldStyle(.plain)
                .font(.system(size: 13))
                .focused(focus, equals: .modelSearch)
                .onSubmit { Task { await model.lookupModel() } }
            Button("Look up") { Task { await model.lookupModel() } }
                .disabled(model.lookupText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        .padding(.horizontal, Space.sm)
        .padding(.vertical, Space.xs)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Color.primary.opacity(0.08), lineWidth: 1))
    }

    private var usage: some View {
        HStack(spacing: Space.lg) {
            labeled("On disk", model.reportedLocalBytes)
            labeled("Disk free", model.system.diskFree.map { ByteFormat.string(from: $0) } ?? "—")
            labeled("Memory", memoryLine)
            Spacer()
        }
        .font(.system(size: 12))
    }

    private var memoryLine: String {
        switch (model.system.memoryFree, model.system.memoryTotal) {
        case let (free?, total?):
            "\(ByteFormat.string(from: free)) free / \(ByteFormat.string(from: total))"
        case let (nil, total?):
            ByteFormat.string(from: total)
        default:
            "—"
        }
    }

    private func labeled(_ title: String, _ value: String) -> some View {
        HStack(spacing: 6) {
            Text(title).foregroundStyle(.secondary)
            Text(value).font(.system(size: 12, design: .monospaced))
        }
    }

    private var localSection: some View {
        VStack(alignment: .leading, spacing: Space.xs) {
            Text("On this Mac")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(.secondary)
            let rows = model.catalog.local.filter { model.matchesLocal($0) }
            if rows.isEmpty {
                Text(model.catalog.local.isEmpty ? "Nothing on this Mac yet." : "No local model matches.")
                    .font(.system(size: 13))
                    .foregroundStyle(.tertiary)
                    .padding(.vertical, Space.xs)
            } else {
                ForEach(rows) { item in
                    localRow(item)
                    Hairline()
                }
            }
        }
    }

    private var registrySection: some View {
        VStack(alignment: .leading, spacing: Space.xs) {
            Text("Registry")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(.secondary)
            columnHeader
            let rows = model.catalog.registry.filter { model.matchesRegistry($0) }
            if rows.isEmpty {
                Text(model.catalog.registry.isEmpty ? "The server has not listed any models. Paste a repo id above." : "No registry model matches.")
                    .font(.system(size: 13))
                    .foregroundStyle(.tertiary)
                    .padding(.vertical, Space.xs)
            } else {
                ForEach(rows) { item in
                    registryRow(item)
                    Hairline()
                }
            }
        }
    }

    private var columnHeader: some View {
        HStack(spacing: Space.sm) {
            Text("Name").frame(maxWidth: .infinity, alignment: .leading)
            Text("Params").frame(width: 72, alignment: .leading)
            Text("Quant").frame(width: 64, alignment: .leading)
            Text("Download").frame(width: 88, alignment: .trailing)
            Text("Remaining").frame(width: 88, alignment: .trailing)
            Text("Fit").frame(width: 88, alignment: .leading)
            Color.clear.frame(width: 96)
        }
        .font(.system(size: 11, weight: .medium))
        .foregroundStyle(.tertiary)
    }

    private func registryRow(_ item: RegistryModel) -> some View {
        let fit = model.residence(for: item)
        let busy = model.downloads.contains { $0.repoID == item.id && ($0.state == .running || $0.state == .queued) }
        return HStack(spacing: Space.sm) {
            VStack(alignment: .leading, spacing: 2) {
                Text(item.name).font(.system(size: 13, weight: .medium)).lineLimit(1)
                Text(item.repoID).font(.system(size: 11, design: .monospaced)).foregroundStyle(.secondary).lineLimit(1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Text(item.parameterCount ?? "—").frame(width: 72, alignment: .leading).font(.system(size: 12))
            Text(item.quant ?? "—").frame(width: 64, alignment: .leading).font(.system(size: 12))
            Text(item.sizeText).frame(width: 88, alignment: .trailing).font(.system(size: 12, design: .monospaced))
            Text(item.remainingText).frame(width: 88, alignment: .trailing).font(.system(size: 12, design: .monospaced))
            FitBadge(residence: fit).frame(width: 88, alignment: .leading)
            Button(busy ? "Downloading" : (item.needsDownload ? "Download" : "On this Mac")) {
                Task { await model.presentDownload(item) }
            }
            .disabled(busy || !item.needsDownload)
            .frame(width: 96, alignment: .trailing)
        }
        .padding(.vertical, 6)
    }

    private func localRow(_ item: LocalModel) -> some View {
        let fit = model.residence(for: item)
        return HStack(spacing: Space.sm) {
            VStack(alignment: .leading, spacing: 2) {
                Text(item.pickerTitle).font(.system(size: 13, weight: .medium)).lineLimit(1)
                Text(item.path).font(.system(size: 11, design: .monospaced)).foregroundStyle(.secondary).lineLimit(1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Text(item.quant ?? "—").font(.system(size: 12)).frame(width: 64, alignment: .leading)
            Text(item.sizeText).font(.system(size: 12, design: .monospaced))
            FitBadge(residence: fit)
            Spacer()
            Menu("Prepare") {
                Button("int4") { model.presentPrepare(path: item.path, quant: "int4") }
                Button("int8") { model.presentPrepare(path: item.path, quant: "int8") }
            }
            .menuStyle(.borderlessButton)
            .fixedSize()
        }
        .padding(.vertical, 6)
    }

    private func resolvedCard(_ item: RegistryModel) -> some View {
        let fit = model.residence(for: item)
        return VStack(alignment: .leading, spacing: Space.sm) {
            Text("Lookup")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(.secondary)
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(item.name).font(.system(size: 15, weight: .semibold))
                    Text(item.repoID).font(.system(size: 12, design: .monospaced)).foregroundStyle(.secondary)
                }
                Spacer()
                Button(item.needsDownload ? "Download" : "On this Mac") {
                    Task { await model.presentDownload(item) }
                }
                .disabled(!item.needsDownload)
                .keyboardShortcut(.defaultAction)
            }
            HStack(spacing: Space.md) {
                meta("Params", item.parameterCount ?? "—")
                meta("Quant", item.quant ?? "—")
                meta("Download", item.sizeText)
                meta("Remaining", item.remainingText)
                if let documented = item.documentedSize {
                    meta("Registry", documented)
                }
                if item.fake {
                    meta("Source", "fake")
                }
                FitBadge(residence: fit)
            }
            if let path = item.targetPath {
                Text(path)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        }
        .padding(Space.md)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Theme.accent(scheme).opacity(0.35), lineWidth: 1))
    }

    private func meta(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.system(size: 11)).foregroundStyle(.tertiary)
            Text(value).font(.system(size: 12, design: .monospaced))
        }
    }
}

struct FitBadge: View {
    var residence: Residence
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        Text(residence.title)
            .font(.system(size: 11, weight: .medium))
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(color.opacity(residence == .unknown ? 0.06 : 0.14), in: Capsule())
            .foregroundStyle(residence == .unknown ? Color.secondary : color)
            .help(residence.detail)
    }

    private var color: Color {
        switch residence {
        case .resident: Theme.accent(scheme)
        case .streamed: Theme.warn
        case .unknown: Color.secondary
        }
    }
}
