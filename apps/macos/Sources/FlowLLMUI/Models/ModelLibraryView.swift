import SwiftUI

struct ModelLibraryView: View {
    @Environment(AppModel.self) private var model
    @State private var sortOrder = [KeyPathComparator(\RegistryModel.name)]

    var body: some View {
        @Bindable var model = model
        VStack(spacing: 0) {
            if case .loading = model.lookup {
                ProgressView("Looking up \(model.lookupText)")
                    .padding()
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            if case .failed(let message) = model.lookup {
                Text(message)
                    .foregroundStyle(.orange)
                    .padding()
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            if case .found(let resolved) = model.lookup {
                lookupRow(resolved)
            }
            if !fitting.isEmpty {
                List {
                    Section("Fits on this Mac") {
                        ForEach(fitting) { item in
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(ModelTitle.line(name: item.name, quant: item.quant))
                                    Text(item.repoID)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                FitLabel(residence: model.residence(for: item))
                                downloadButton(item, prominent: false)
                            }
                        }
                    }
                }
                .frame(minHeight: 88, maxHeight: 220)
            }
            Table(sortedRegistry, sortOrder: $sortOrder) {
                TableColumn("Name", value: \.name) { item in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.name)
                        Text(item.repoID)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                TableColumn("Quant", value: \.quant) { item in
                    Text(item.quant ?? "")
                }
                TableColumn("Size", value: \.downloadSize) { item in
                    Text(Known.text(item.sizeText) ?? "")
                }
                TableColumn("Fit") { item in
                    FitLabel(residence: model.residence(for: item))
                }
                TableColumn("") { item in
                    downloadButton(item, prominent: false)
                }
            }
        }
        .navigationTitle("Models")
        .flowSubtitle("A download starts only after you confirm the size.")
        .searchable(text: $model.lookupText, placement: .toolbar, prompt: "Hugging Face repo id")
        .onSubmit(of: .search) { Task { await model.lookupModel() } }
    }

    private var fitting: [RegistryModel] {
        model.catalog.registry.filter { model.residence(for: $0) == .resident }
    }

    private var sortedRegistry: [RegistryModel] {
        model.catalog.registry.sorted(using: sortOrder)
    }

    private func lookupRow(_ item: RegistryModel) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(ModelTitle.line(name: item.name, quant: item.quant))
                    .font(.headline)
                Text(item.repoID)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                if let size = Known.text(item.sizeText) {
                    Text(size).foregroundStyle(.secondary)
                }
                FitLabel(residence: model.residence(for: item))
                if item.fake {
                    Text("The server marked this resolve as a fixture.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
            downloadButton(item, prominent: true)
        }
        .padding()
    }

    @ViewBuilder
    private func downloadButton(_ item: RegistryModel, prominent: Bool) -> some View {
        let busy = model.downloads.contains { $0.repoID == item.id && ($0.state == .running || $0.state == .queued) }
        let title = busy ? "Downloading" : (item.needsDownload ? "Download" : "On this Mac")
        if prominent {
            Button(title) { Task { await model.presentDownload(item) } }
                .modifier(ProminentAction())
                .disabled(busy || !item.needsDownload)
        } else {
            Button(title) { Task { await model.presentDownload(item) } }
                .disabled(busy || !item.needsDownload)
        }
    }
}
