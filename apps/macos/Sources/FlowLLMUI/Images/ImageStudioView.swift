import AppKit
import SwiftUI

struct ImageStudioView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        ScrollView {
            VStack(alignment: .leading, spacing: Space.lg) {
                Text("Images")
                    .font(.system(size: 20, weight: .semibold))
                Text("Qwen-Image through the server. Nothing is fetched until you confirm.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                TextField("Prompt", text: $model.imagePrompt, axis: .vertical)
                    .lineLimit(3...6)
                    .textFieldStyle(.plain)
                    .font(.system(size: 14))
                    .padding(Space.sm)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Color.primary.opacity(0.08), lineWidth: 1))
                HStack(spacing: Space.lg) {
                    Stepper(value: $model.imageSteps, in: 1...80) {
                        Text("Steps  \(model.imageSteps)")
                            .font(.system(size: 13, design: .monospaced))
                    }
                    .help("Sent as the request. The command line default is 20.")
                    Picker("Size", selection: $model.imageSize) {
                        Text("512").tag(512)
                        Text("768").tag(768)
                        Text("1024").tag(1024)
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 220)
                    Spacer()
                    Button("Generate") { model.askImage() }
                        .disabled(model.imagePrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
                if model.toolKind == .image, let session = model.toolJob {
                    JobConsole(session: session) { Task { await model.cancelTool() } }
                }
                result
            }
            .padding(Space.lg)
            .frame(maxWidth: 760, alignment: .leading)
        }
    }

    @ViewBuilder
    private var result: some View {
        if model.toolKind == .image, let path = model.imagePath, let image = NSImage(contentsOfFile: path) {
            VStack(alignment: .leading, spacing: Space.xs) {
                Image(nsImage: image)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(maxWidth: 512)
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                Text(path)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        } else if model.toolKind == .image, let data = model.imageData, let image = NSImage(data: data) {
            Image(nsImage: image)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .frame(maxWidth: 512)
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
    }
}
