import SwiftUI

struct JobsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Space.lg) {
                PageHeader(title: "Downloads", subtitle: "Confirmed downloads resume after a relaunch. A job that was never confirmed is not here.")
                if let session = model.downloadJob {
                    JobConsole(session: session) { Task { await model.cancelActiveDownload() } }
                }
                if let session = model.toolJob {
                    JobConsole(session: session) { Task { await model.cancelTool() } }
                }
                if model.downloads.isEmpty && model.downloadJob == nil && model.toolJob == nil {
                    MaterialCard {
                        VStack(alignment: .leading, spacing: Space.md) {
                            Text("No downloads yet")
                                .font(.system(size: 18, weight: .semibold))
                            Text("Look up a model and confirm the size. Progress, bytes, and speed show up on that job.")
                                .font(.system(size: 14))
                                .foregroundStyle(.secondary)
                            AccentButton(title: "Browse models", systemImage: "square.stack.3d.up") {
                                model.section = .models
                            }
                        }
                        .frame(maxWidth: .infinity, minHeight: 200, alignment: .topLeading)
                    }
                } else {
                    JobsList()
                }
            }
            .padding(Space.lg)
            .frame(maxWidth: 880)
            .frame(maxWidth: .infinity, alignment: .center)
        }
    }
}

struct JobsList: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(spacing: Space.sm) {
            ForEach(model.downloads) { record in
                MaterialCard {
                    HStack(alignment: .center, spacing: Space.md) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(record.name.isEmpty ? record.repoID : record.name)
                                .font(.system(size: 15, weight: .semibold))
                                .lineLimit(1)
                            Text(record.repoID)
                                .font(.system(size: 12, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                            HStack(spacing: Space.sm) {
                                Text(record.state.rawValue.capitalized)
                                    .font(.system(size: 12, weight: .semibold))
                                if let size = record.byteSize {
                                    Text(ByteFormat.string(from: size))
                                        .font(.system(size: 12))
                                        .foregroundStyle(.secondary)
                                }
                                if record.prepare != .none {
                                    Text(record.prepare.title)
                                        .font(.system(size: 12))
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                        Spacer()
                        if record.state == .running || record.state == .queued {
                            Button("Cancel") { Task { await model.cancelActiveDownload() } }
                                .controlSize(.large)
                        }
                    }
                }
            }
        }
    }
}
