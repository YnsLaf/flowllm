import AppKit
import SwiftUI

struct ImageStudioView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        HStack(alignment: .top, spacing: Space.md) {
            form
                .frame(width: 400)
            canvas
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(Space.lg)
    }

    private var form: some View {
        @Bindable var model = model
        return VStack(alignment: .leading, spacing: Space.md) {
            PageHeader(title: "Images", subtitle: "Qwen-Image through the server. A download, if one is needed, waits for you to confirm.")
            TextField("Describe the image", text: $model.imagePrompt, axis: .vertical)
                .lineLimit(6...12)
                .textFieldStyle(.plain)
                .font(.system(size: 15))
                .padding(Space.md)
                .frame(minHeight: 160, alignment: .topLeading)
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            MaterialCard {
                VStack(alignment: .leading, spacing: Space.md) {
                    VStack(alignment: .leading, spacing: Space.xs) {
                        Text("Steps")
                            .font(.system(size: 13, weight: .semibold))
                        Stepper(value: $model.imageSteps, in: 1...80) {
                            Text("\(model.imageSteps)")
                                .font(.system(size: 20, weight: .semibold))
                                .monospacedDigit()
                        }
                        .controlSize(.large)
                        Text("Sent with the request. The command default is 20.")
                            .font(.system(size: 12))
                            .foregroundStyle(.secondary)
                    }
                    VStack(alignment: .leading, spacing: Space.xs) {
                        Text("Size")
                            .font(.system(size: 13, weight: .semibold))
                        Picker("Size", selection: $model.imageSize) {
                            Text("512").tag(512)
                            Text("768").tag(768)
                            Text("1024").tag(1024)
                        }
                        .pickerStyle(.segmented)
                        .controlSize(.large)
                    }
                }
            }
            AccentButton(
                title: "Generate",
                systemImage: "sparkles",
                enabled: !model.imagePrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ) {
                model.askImage()
            }
            if model.toolKind == .image, let session = model.toolJob {
                JobConsole(session: session) { Task { await model.cancelTool() } }
            }
            Spacer(minLength: 0)
        }
    }

    private var canvas: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .fill(.regularMaterial)
            if let image = preview {
                Image(nsImage: image)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .padding(Space.lg)
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            } else {
                VStack(spacing: Space.md) {
                    FlowMark()
                        .frame(width: 72, height: 72)
                    Text("Images land here")
                        .font(.system(size: 22, weight: .semibold))
                    Text("The preview stays empty until a job returns a file.")
                        .font(.system(size: 14))
                        .foregroundStyle(.secondary)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .overlay(alignment: .bottomLeading) {
            if let path = model.toolKind == .image ? model.imagePath : nil {
                Text(path)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .lineLimit(1)
                    .padding(Space.md)
            }
        }
    }

    private var preview: NSImage? {
        guard model.toolKind == .image else { return nil }
        if let path = model.imagePath, let image = NSImage(contentsOfFile: path) { return image }
        if let data = model.imageData, let image = NSImage(data: data) { return image }
        return nil
    }
}
