import AppKit
import SwiftUI

struct ImageStudioView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        HSplitView {
            Form {
                Section {
                    TextField("Describe the image", text: $model.imagePrompt, axis: .vertical)
                        .lineLimit(5...12)
                } header: {
                    Text("Prompt")
                } footer: {
                    Text("Qwen-Image through the server. A download, if one is needed, waits for you to confirm.")
                }
                Section("Output") {
                    Stepper(value: $model.imageSteps, in: 1...80) {
                        Text("Steps: \(model.imageSteps)")
                    }
                    Picker("Size", selection: $model.imageSize) {
                        Text("512").tag(512)
                        Text("768").tag(768)
                        Text("1024").tag(1024)
                    }
                }
                Section {
                    Button("Generate") { model.askImage() }
                        .modifier(ProminentAction())
                        .disabled(model.imagePrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
                if model.toolKind == .image, let session = model.toolJob {
                    Section("Progress") {
                        JobConsole(session: session) { Task { await model.cancelTool() } }
                    }
                }
            }
            .formStyle(.grouped)
            .scrollContentBackground(.hidden)
            .frame(minWidth: 340, idealWidth: 400, maxWidth: 460)
            preview
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .navigationTitle("Images")
        .flowSubtitle("The preview stays empty until a job returns a file.")
    }

    @ViewBuilder
    private var preview: some View {
        if let image = rendered {
            VStack(alignment: .leading, spacing: Space.sm) {
                Image(nsImage: image)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                if let path = model.imagePath {
                    Text(path)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                Spacer(minLength: 0)
            }
            .padding()
        } else {
            ContentUnavailableView(
                "No image yet",
                systemImage: "photo",
                description: Text("Generate to put the result here.")
            )
        }
    }

    private var rendered: NSImage? {
        guard model.toolKind == .image else { return nil }
        if let path = model.imagePath, let image = NSImage(contentsOfFile: path) { return image }
        if let data = model.imageData, let image = NSImage(data: data) { return image }
        return nil
    }
}
