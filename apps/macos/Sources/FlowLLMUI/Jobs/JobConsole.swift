import SwiftUI

struct JobConsole: View {
    var session: JobSession
    var onCancel: (() -> Void)?

    var body: some View {
        VStack(alignment: .leading, spacing: Space.sm) {
            HStack(alignment: .center, spacing: Space.sm) {
                LogoProgressRing(fraction: session.fraction, indeterminate: session.indeterminate)
                    .frame(width: 44, height: 44)
                    .accessibilityLabel(session.byteLine)
                VStack(alignment: .leading, spacing: 2) {
                    Text(session.title)
                        .font(.system(size: 13, weight: .semibold))
                    Text(session.label.isEmpty ? session.byteLine : session.label)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text("\(session.byteLine)   \(session.rateLine)")
                        .font(.system(size: 12, design: .monospaced))
                }
                Spacer()
                if let onCancel, !session.finished {
                    Button("Cancel", action: onCancel)
                }
            }
            if let error = session.error {
                Text(error)
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.warn)
            }
            if !session.logs.isEmpty {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        ForEach(Array(session.logs.enumerated()), id: \.offset) { _, line in
                            Text(line)
                                .font(.system(size: 11, design: .monospaced))
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .textSelection(.enabled)
                        }
                    }
                }
                .frame(maxHeight: 180)
                .padding(Space.xs)
                .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
            if let result = session.result {
                Text(result.pretty())
                    .font(.system(size: 11, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(Space.md)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Color.primary.opacity(0.08), lineWidth: 1))
    }
}

struct DownloadFooter: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if let session = model.downloadJob, !session.finished || session.error != nil {
            VStack(spacing: 0) {
                Hairline()
                HStack(spacing: Space.xs) {
                    LogoProgressRing(fraction: session.fraction, indeterminate: session.indeterminate)
                        .frame(width: 32, height: 32)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(session.title)
                            .font(.system(size: 11, weight: .semibold))
                            .lineLimit(1)
                        Text(session.byteLine)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                        Text(session.rateLine)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                    if !session.finished {
                        Button("Cancel") { Task { await model.cancelActiveDownload() } }
                            .buttonStyle(.borderless)
                            .font(.system(size: 11))
                    }
                }
                .padding(Space.xs)
            }
        }
    }
}
