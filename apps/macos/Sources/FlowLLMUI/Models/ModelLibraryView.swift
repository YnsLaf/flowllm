import SwiftUI

struct ModelLibraryView: View {
    @Environment(AppModel.self) private var model
    var focus: FocusState<FocusField?>.Binding

    var body: some View {
        @Bindable var model = model
        ScrollView {
            VStack(alignment: .leading, spacing: Space.lg) {
                PageHeader(
                    title: "Models",
                    subtitle: "Look up a repo, then confirm the size before anything is written to disk."
                )
                search
                if case .loading = model.lookup {
                    HStack(spacing: Space.sm) {
                        LogoProgressRing(fraction: nil, indeterminate: true)
                            .frame(width: 28, height: 28)
                        Text("Looking up \(model.lookupText)")
                            .font(.system(size: 14))
                            .foregroundStyle(.secondary)
                    }
                }
                if case .failed(let message) = model.lookup {
                    Text(message)
                        .font(.system(size: 14))
                        .foregroundStyle(Theme.warn)
                }
                if case .found(let resolved) = model.lookup {
                    resolvedCard(resolved)
                }
                if !fitting.isEmpty {
                    section("Fits on this Mac") {
                        LazyVGrid(columns: [GridItem(.flexible(), spacing: Space.sm), GridItem(.flexible(), spacing: Space.sm)], spacing: Space.sm) {
                            ForEach(fitting) { item in
                                registryCard(item)
                            }
                        }
                    }
                }
                section("On this Mac") {
                    let rows = model.catalog.local
                    if rows.isEmpty {
                        Text("Nothing is installed yet.")
                            .font(.system(size: 14))
                            .foregroundStyle(.secondary)
                    } else {
                        LazyVGrid(columns: [GridItem(.flexible(), spacing: Space.sm), GridItem(.flexible(), spacing: Space.sm)], spacing: Space.sm) {
                            ForEach(rows) { item in
                                localCard(item)
                            }
                        }
                    }
                }
                if !model.catalog.registry.isEmpty {
                    section("Registry") {
                        LazyVGrid(columns: [GridItem(.flexible(), spacing: Space.sm), GridItem(.flexible(), spacing: Space.sm)], spacing: Space.sm) {
                            ForEach(model.catalog.registry) { item in
                                registryCard(item)
                            }
                        }
                    }
                }
                if model.downloadJob != nil || !model.downloads.isEmpty {
                    section("Downloads") {
                        JobsList()
                    }
                }
                if let error = Known.text(model.libraryError) {
                    Text(error)
                        .font(.system(size: 13))
                        .foregroundStyle(Theme.warn)
                }
            }
            .padding(Space.lg)
            .frame(maxWidth: 1040)
            .frame(maxWidth: .infinity, alignment: .center)
        }
    }

    private var fitting: [RegistryModel] {
        model.catalog.registry.filter { model.residence(for: $0) == .resident }
    }

    private var search: some View {
        @Bindable var model = model
        return HStack(spacing: Space.sm) {
            Image(systemName: "magnifyingglass")
                .foregroundStyle(.secondary)
            TextField("Hugging Face repo id", text: $model.lookupText)
                .textFieldStyle(.plain)
                .font(.system(size: 15))
                .focused(focus, equals: .modelSearch)
                .onSubmit { Task { await model.lookupModel() } }
            AccentButton(title: "Look up", systemImage: "arrow.right", enabled: !model.lookupText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) {
                Task { await model.lookupModel() }
            }
        }
        .padding(.leading, Space.md)
        .padding(.trailing, Space.xs)
        .padding(.vertical, Space.xs)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private func section(_ title: String, @ViewBuilder content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: Space.sm) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(.secondary)
            content()
        }
    }

    private func resolvedCard(_ item: RegistryModel) -> some View {
        MaterialCard {
            VStack(alignment: .leading, spacing: Space.sm) {
                HStack(alignment: .firstTextBaseline) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(ModelTitle.line(name: item.name, quant: item.quant))
                            .font(.system(size: 18, weight: .semibold))
                        Text(item.repoID)
                            .font(.system(size: 12, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                    Spacer()
                    downloadButton(item)
                }
                facts(item)
                if item.fake {
                    Text("The server marked this resolve as a fixture. The byte count is not a model size.")
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    private func registryCard(_ item: RegistryModel) -> some View {
        MaterialCard {
            VStack(alignment: .leading, spacing: Space.sm) {
                Text(ModelTitle.line(name: item.name, quant: item.quant))
                    .font(.system(size: 15, weight: .semibold))
                    .lineLimit(2)
                Text(item.repoID)
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                facts(item)
                downloadButton(item)
            }
        }
    }

    private func localCard(_ item: LocalModel) -> some View {
        let fit = model.residence(for: item)
        return MaterialCard {
            VStack(alignment: .leading, spacing: Space.sm) {
                Text(ModelTitle.line(name: item.pickerTitle, quant: item.quant))
                    .font(.system(size: 15, weight: .semibold))
                    .lineLimit(2)
                if let size = Known.text(item.sizeText) {
                    Text(size)
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                }
                if fit != .unknown {
                    FitBadge(residence: fit)
                }
                HStack {
                    Button("Use in chat") { model.selectedModel = item.ref; model.section = .chat }
                        .controlSize(.large)
                    Menu("Prepare") {
                        Button("int4") { model.presentPrepare(path: item.path, quant: "int4") }
                        Button("int8") { model.presentPrepare(path: item.path, quant: "int8") }
                    }
                    .controlSize(.large)
                }
            }
        }
    }

    @ViewBuilder
    private func facts(_ item: RegistryModel) -> some View {
        let fit = model.residence(for: item)
        FlowLayout(spacing: Space.xs) {
            if let size = Known.text(item.sizeText) {
                meta("Size", size)
            }
            if let count = Known.text(item.parameterCount) {
                meta("Params", count)
            }
            if let remaining = Known.text(item.remainingText) {
                meta("Remaining", remaining)
            }
            if let documented = Known.text(item.documentedSize), documented != item.sizeText {
                meta("Registry", documented)
            }
            if fit != .unknown {
                FitBadge(residence: fit)
            }
        }
    }

    private func meta(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 13, weight: .medium))
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    private func downloadButton(_ item: RegistryModel) -> some View {
        let busy = model.downloads.contains { $0.repoID == item.id && ($0.state == .running || $0.state == .queued) }
        return AccentButton(
            title: busy ? "Downloading" : (item.needsDownload ? "Download" : "On this Mac"),
            systemImage: item.needsDownload ? "arrow.down" : "checkmark",
            enabled: item.needsDownload && !busy
        ) {
            Task { await model.presentDownload(item) }
        }
    }
}

/// Simple wrapping row. A custom layout keeps the cards from inventing a table.
struct FlowLayout: Layout {
    var spacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width ?? 600
        var x: CGFloat = 0
        var y: CGFloat = 0
        var row: CGFloat = 0
        for view in subviews {
            let size = view.sizeThatFits(.unspecified)
            if x > 0, x + size.width > width {
                x = 0
                y += row + spacing
                row = 0
            }
            row = max(row, size.height)
            x += size.width + spacing
        }
        return CGSize(width: width, height: y + row)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        var y = bounds.minY
        var row: CGFloat = 0
        for view in subviews {
            let size = view.sizeThatFits(.unspecified)
            if x > bounds.minX, x + size.width > bounds.maxX {
                x = bounds.minX
                y += row + spacing
                row = 0
            }
            view.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(width: size.width, height: size.height))
            x += size.width + spacing
            row = max(row, size.height)
        }
    }
}

struct FitBadge: View {
    var residence: Residence
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        if residence != .unknown {
            Text(residence.title)
                .font(.system(size: 12, weight: .semibold))
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(color.opacity(0.16), in: Capsule())
                .foregroundStyle(color)
                .help(residence.detail)
        }
    }

    private var color: Color {
        switch residence {
        case .resident: Theme.accent(scheme)
        case .streamed: Theme.warn
        case .unknown: Color.secondary
        }
    }
}
