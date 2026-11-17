import SwiftUI

struct JobsView: View {
    @Environment(AppModel.self) private var model
    @State private var sortOrder = [KeyPathComparator(\DownloadRecord.name)]

    var body: some View {
        VStack(spacing: 0) {
            if let session = model.downloadJob {
                JobConsole(session: session) { Task { await model.cancelActiveDownload() } }
                    .padding()
            }
            if let session = model.toolJob {
                JobConsole(session: session) { Task { await model.cancelTool() } }
                    .padding()
            }
            if model.downloads.isEmpty && model.downloadJob == nil && model.toolJob == nil {
                ContentUnavailableView(
                    "No downloads",
                    systemImage: "arrow.down.circle",
                    description: Text("Look up a model and confirm the size. Confirmed downloads resume after a relaunch.")
                )
            } else {
                Table(sorted, sortOrder: $sortOrder) {
                    TableColumn("Name", value: \.name) { record in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(record.name.isEmpty ? record.repoID : record.name)
                            Text(record.repoID)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    TableColumn("State") { record in
                        Text(record.state.rawValue.capitalized)
                    }
                    TableColumn("Size") { record in
                        Text(record.byteSize.map { ByteFormat.string(from: $0) } ?? "")
                    }
                    TableColumn("Prepare") { record in
                        Text(record.prepare == .none ? "" : record.prepare.title)
                    }
                }
                .scrollContentBackground(.hidden)
                .frame(height: min(560, CGFloat(sorted.count) * 48 + 36), alignment: .top)
            }
        }
        .navigationTitle("Downloads")
        .flowSubtitle("A job that was never confirmed is not listed.")
    }

    private var sorted: [DownloadRecord] {
        model.downloads.sorted(using: sortOrder)
    }
}
