import SwiftUI

struct DownloadSheet: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme
    @State private var prepare: PrepareChoice = .none

    var body: some View {
        if let offer = model.downloadOffer {
            VStack(alignment: .leading, spacing: Space.md) {
                HStack(alignment: .center, spacing: Space.md) {
                    FlowMark()
                        .frame(width: 54, height: 40)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(offer.name)
                            .font(.system(size: 16, weight: .semibold))
                        Text(offer.repoID)
                            .font(.system(size: 12, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                }
                facts(offer)
                if let note = diskNote(offer) {
                    Text(note)
                        .font(.system(size: 12))
                        .foregroundStyle(Theme.warn)
                }
                Text(offer.residence.detail)
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                if offer.fake {
                    Text("This resolve response is marked fake. The byte count is the server's fixture, not a model size. Speeds from this engine stay empty.")
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                VStack(alignment: .leading, spacing: Space.xs) {
                    Text("Prepare after download")
                        .font(.system(size: 12, weight: .medium))
                    Picker("Prepare after download", selection: $prepare) {
                        ForEach(PrepareChoice.allCases, id: \.self) { choice in
                            Text(choice.title).tag(choice)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .disabled(!offer.prepareSupported)
                    Text(offer.prepareSupported ? prepareNote : (offer.prepareReason ?? "Prepare is not available for this file."))
                        .font(.system(size: 11))
                        .foregroundStyle(.tertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if !offer.canConfirm {
                    Text(blockedReason(offer))
                        .font(.system(size: 12))
                        .foregroundStyle(Theme.warn)
                }
                HStack {
                    Spacer()
                    Button("Cancel") { model.dismissOffer() }
                        .keyboardShortcut(.cancelAction)
                        .controlSize(.large)
                    AccentButton(title: "Download", systemImage: "arrow.down", enabled: offer.canConfirm) {
                        Task { await model.confirmDownload(prepare: prepare) }
                    }
                    .keyboardShortcut(.defaultAction)
                }
            }
            .padding(Space.lg)
            .frame(width: 480)
            .onAppear { prepare = offer.prepareSupported ? offer.prepare : .none }
        }
    }

    private func facts(_ offer: DownloadOffer) -> some View {
        VStack(alignment: .leading, spacing: Space.xs) {
            if let size = Known.text(offer.sizeText) { fact("Download", size) }
            if let documented = Known.text(offer.documentedSize), documented != offer.sizeText {
                fact("Registry", documented)
            }
            if let remaining = Known.text(offer.remainingText) { fact("Remaining", remaining) }
            fact("Target", offer.targetPath ?? "Reported when the download finishes")
            if let quant = Known.text(offer.quant) { fact("Quant", quant) }
            if let count = Known.text(offer.parameterCount) { fact("Params", count) }
            if let free = offer.diskFree { fact("Disk free", ByteFormat.string(from: free)) }
            if offer.residence != .unknown { fact("Fit", offer.residence.title) }
        }
    }

    private func fact(_ title: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: Space.sm) {
            Text(title)
                .font(.system(size: 12))
                .foregroundStyle(.secondary)
                .frame(width: 88, alignment: .leading)
            Text(value)
                .font(.system(size: 12, design: .monospaced))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func diskNote(_ offer: DownloadOffer) -> String? {
        let need = offer.diskNeeded ?? offer.byteSize
        guard let free = offer.diskFree, let need, free < need else { return nil }
        return "Free disk \(ByteFormat.string(from: free)) is below the reported size."
    }

    private var prepareNote: String {
        switch prepare {
        case .none:
            "The file is left as downloaded."
        case .int4, .int8:
            "After the download, the app asks the server to prepare \(prepare.title) shards. That writes another copy. Its size shows up on the job."
        }
    }

    private func blockedReason(_ offer: DownloadOffer) -> String {
        if offer.byteSize == nil && (offer.documentedSize?.isEmpty != false) {
            return "The server did not report a download size."
        }
        if !offer.needsDownload {
            return "This model is already on this Mac."
        }
        return "The download cannot be confirmed yet."
    }
}

struct WarningSheet: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if let warning = model.pendingWarning {
            VStack(alignment: .leading, spacing: Space.md) {
                Text(warning.title)
                    .font(.system(size: 16, weight: .semibold))
                Text(warning.message)
                    .font(.system(size: 13))
                    .foregroundStyle(.primary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack {
                    Spacer()
                    Button("Cancel") { model.pendingWarning = nil }
                        .keyboardShortcut(.cancelAction)
                    Button(warning.confirm) { Task { await model.confirmWarning() } }
                        .keyboardShortcut(.defaultAction)
                }
            }
            .padding(Space.lg)
            .frame(width: 460)
        }
    }
}
