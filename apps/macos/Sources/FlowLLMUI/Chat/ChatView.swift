import AppKit
import SwiftUI

struct ChatView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    var focus: FocusState<FocusField?>.Binding

    private let suggestions: [(label: String, prompt: String)] = [
        ("Transformer layer", "Explain what a transformer layer does."),
        ("Prefill vs decode", "What is the difference between prefill and decode?"),
        ("Before a download", "What should I check before a long download?"),
        ("Image prompt", "Help me write a prompt for an image."),
    ]

    var body: some View {
        VStack(spacing: 0) {
            if let chat = model.selectedChat, !chat.messages.isEmpty {
                transcript(chat)
            } else {
                suggestionsRow
            }
            if let error = Known.text(model.chatError) {
                Text(error)
                    .font(.callout)
                    .foregroundStyle(.orange)
                    .frame(maxWidth: 720, alignment: .leading)
                    .padding(.bottom, Space.xs)
            }
            composer
        }
        .flowSubtitle("Messages stay on this Mac")
    }

    private func transcript(_ chat: Conversation) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: Space.lg) {
                    ForEach(chat.messages) { message in
                        MessageRow(
                            message: message,
                            streaming: model.streaming && message.id == chat.messages.last?.id && message.role == "assistant",
                            phase: model.generationPhase,
                            onCopy: { Pasteboard.copy(message.content) },
                            onRegenerate: message.id == chat.messages.last?.id && message.role == "assistant" && !model.streaming
                                ? { Task { await model.regenerate() } }
                                : nil
                        )
                        .id(message.id)
                    }
                }
                .padding(.vertical, Space.lg)
                .frame(maxWidth: 720)
                .frame(maxWidth: .infinity)
            }
            .onChange(of: chat.messages.last?.content) { _, _ in
                if let id = chat.messages.last?.id {
                    if reduceMotion {
                        proxy.scrollTo(id, anchor: .bottom)
                    } else {
                        withAnimation(.easeOut(duration: 0.18)) {
                            proxy.scrollTo(id, anchor: .bottom)
                        }
                    }
                }
            }
        }
    }

    private var suggestionsRow: some View {
        VStack(spacing: Space.md) {
            Spacer(minLength: Space.lg)
            Text("What do you want to run?")
                .font(.largeTitle.weight(.semibold))
            Text("Pick a model on this Mac, then send a message. Speeds stay blank until the engine reports them.")
                .font(.title3)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 460)
            modelChoices
            GlassGroup {
                HStack(spacing: Space.xs) {
                    ForEach(suggestions, id: \.label) { item in
                        Button(item.label) {
                            model.draft = item.prompt
                            focus.wrappedValue = .composer
                        }
                        .modifier(GlassChip())
                    }
                }
            }
            Spacer(minLength: Space.lg)
        }
        .padding(.horizontal, Space.lg)
        .frame(maxWidth: 720)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder
    private var modelChoices: some View {
        if model.catalog.local.isEmpty {
            Button("Choose a model") { model.section = .models }
                .primaryAction()
        } else {
            Picker("Model", selection: Bindable(model).selectedModel) {
                Text("Choose a model").tag("")
                ForEach(model.catalog.local) { item in
                    Text(ModelTitle.line(name: item.pickerTitle, quant: item.quant)).tag(item.ref)
                }
            }
            .pickerStyle(.menu)
            .controlSize(.large)
        }
    }

    private var composer: some View {
        @Bindable var model = model
        return VStack(spacing: Space.xs) {
            LiveStatus()
            HStack(alignment: .bottom, spacing: Space.sm) {
                Button(action: attach) {
                    Image(systemName: "paperclip")
                        .symbolRenderingMode(.hierarchical)
                }
                .buttonStyle(.borderless)
                .help("Add a file path to the message")
                .accessibilityLabel("Attach a file")
                TextField("Message", text: $model.draft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .lineLimit(1...8)
                    .focused(focus, equals: .composer)
                    .onSubmit { Task { await model.send() } }
                Button {
                    if model.streaming {
                        Task { await model.stop() }
                    } else {
                        Task { await model.send() }
                    }
                } label: {
                    Image(systemName: model.streaming ? "stop" : "arrow.up")
                        .symbolRenderingMode(.hierarchical)
                }
                .primaryAction()
                .disabled(!model.streaming && (model.selectedModel.isEmpty || model.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
                .accessibilityLabel(model.streaming ? "Stop" : "Send")
                .keyboardShortcut(.return, modifiers: .command)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .glassCapsule()
        }
        .padding(.horizontal, Space.lg)
        .padding(.bottom, 28)
        .frame(maxWidth: 720)
        .frame(maxWidth: .infinity)
    }

    private func attach() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Add"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if model.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            model.draft = url.path
        } else {
            model.draft += "\n\(url.path)"
        }
        focus.wrappedValue = .composer
    }
}

struct MessageRow: View {
    var message: ChatTurn
    var streaming: Bool
    var phase: PhaseState?
    var onCopy: () -> Void
    var onRegenerate: (() -> Void)?
    @State private var hovered = false

    var body: some View {
        HStack(alignment: .top) {
            if message.role == "user" { Spacer(minLength: 48) }
            VStack(alignment: message.role == "user" ? .trailing : .leading, spacing: Space.xs) {
                bubble
                if hovered || streaming {
                    HStack(spacing: Space.sm) {
                        Button("Copy", action: onCopy)
                        if let onRegenerate {
                            Button("Regenerate", action: onRegenerate)
                        }
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.small)
                }
            }
            if message.role != "user" { Spacer(minLength: 48) }
        }
        .onHover { hovered = $0 }
    }

    @ViewBuilder
    private var bubble: some View {
        if message.role == "user" {
            Text(message.content)
                .textSelection(.enabled)
                .padding(.horizontal, Space.sm)
                .padding(.vertical, Space.xs)
                .background(.quaternary, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        } else if message.content.isEmpty && streaming {
            VStack(alignment: .leading, spacing: Space.sm) {
                BlockBanner(started: Date(), playIntro: true)
                Text(phaseLabel)
                    .foregroundStyle(.secondary)
            }
        } else {
            VStack(alignment: .leading, spacing: Space.xs) {
                MarkdownView(text: message.content)
                if streaming {
                    ProgressView()
                        .controlSize(.small)
                }
            }
        }
    }

    private var phaseLabel: String {
        switch phase?.name {
        case "loading": "Loading"
        case "prefill": "Prefill"
        case "decode": "Decode"
        case let name?: name
        default: "Waiting"
        }
    }
}

struct LiveStatus: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let line = items.joined(separator: "  ·  ")
        if line.isEmpty {
            EmptyView()
        } else {
            HStack(spacing: Space.sm) {
                Text(line)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if model.stats?.layersResident != nil || model.stats?.layersStreamed != nil {
                    LayerStrip(resident: model.stats?.layersResident, streamed: model.stats?.layersStreamed)
                }
            }
        }
    }

    private var items: [String] {
        var lines: [String] = []
        if let rate = model.stats?.tokPerS, rate.isFinite {
            lines.append(LiveNumber.tokensPerSecond(rate))
        }
        if let backend = Known.text(model.stats?.backend) {
            lines.append(backend)
        }
        if let free = model.stats?.memoryFree {
            lines.append("\(ByteFormat.string(from: free)) free")
        }
        if model.stats?.fake == true {
            lines.append("fake engine")
        }
        return lines
    }
}
