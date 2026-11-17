import AppKit
import SwiftUI

struct ChatView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var scheme
    var focus: FocusState<FocusField?>.Binding

    private let suggestions = [
        "Explain what a transformer layer does.",
        "What is the difference between prefill and decode?",
        "What should I check before a long download?",
        "Help me write a prompt for an image.",
    ]

    var body: some View {
        VStack(spacing: 0) {
            if let chat = model.selectedChat, !chat.messages.isEmpty {
                transcript(chat)
            } else {
                empty
            }
            if let error = Known.text(model.chatError) {
                Text(error)
                    .font(.system(size: 13))
                    .foregroundStyle(Theme.warn)
                    .frame(maxWidth: 760, alignment: .leading)
                    .padding(.horizontal, Space.lg)
                    .padding(.bottom, Space.xs)
            }
            composer
        }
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
                .padding(.horizontal, Space.xl)
                .padding(.vertical, Space.lg)
                .frame(maxWidth: 760)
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

    private var empty: some View {
        ScrollView {
            VStack(spacing: Space.lg) {
                VStack(spacing: Space.xs) {
                    Text("What do you want to run?")
                        .font(.system(size: 28, weight: .semibold))
                    Text("Pick a model on this Mac, then send a message. Speeds stay blank until the engine reports them.")
                        .font(.system(size: 14))
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 460)
                }
                modelPicker
                LazyVGrid(columns: [GridItem(.flexible(), spacing: Space.sm), GridItem(.flexible(), spacing: Space.sm)], spacing: Space.sm) {
                    ForEach(suggestions, id: \.self) { line in
                        Button {
                            model.draft = line
                            focus.wrappedValue = .composer
                        } label: {
                            Text(line)
                                .font(.system(size: 13))
                                .foregroundStyle(.primary)
                                .multilineTextAlignment(.leading)
                                .frame(maxWidth: .infinity, minHeight: 64, alignment: .leading)
                                .padding(Space.md)
                                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                        }
                        .buttonStyle(PressStyle())
                    }
                }
            }
            .padding(.horizontal, Space.xl)
            .padding(.vertical, Space.xl)
            .frame(maxWidth: 720)
            .frame(maxWidth: .infinity)
        }
    }

    @ViewBuilder
    @ViewBuilder
    private var modelPicker: some View {
        if model.catalog.local.isEmpty {
            AccentButton(title: "Choose a model", systemImage: "cpu") {
                model.section = .models
            }
        } else {
            Picker("Model", selection: Bindable(model).selectedModel) {
                Text("Choose a model").tag("")
                ForEach(model.catalog.local) { item in
                    Text(ModelTitle.line(name: item.pickerTitle, quant: item.quant)).tag(item.ref)
                }
            }
            .pickerStyle(.menu)
            .controlSize(.large)
            .tint(Theme.accent(scheme))
        }
    }

    private var composer: some View {
        @Bindable var model = model
        return VStack(spacing: Space.xs) {
            LiveStatus()
            HStack(alignment: .bottom, spacing: Space.sm) {
                Button(action: attach) {
                    Image(systemName: "paperclip")
                        .font(.system(size: 15, weight: .medium))
                        .symbolRenderingMode(.hierarchical)
                        .frame(width: 32, height: 32)
                }
                .buttonStyle(PressStyle())
                .help("Add a file path to the message")
                .accessibilityLabel("Attach a file")
                TextField("Message", text: $model.draft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 15))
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
                    Image(systemName: model.streaming ? "stop.fill" : "arrow.up")
                        .font(.system(size: 14, weight: .bold))
                        .foregroundStyle(scheme == .dark ? Color.black : Color.white)
                        .frame(width: 32, height: 32)
                        .background(Circle().fill(Theme.accent(scheme)))
                }
                .buttonStyle(PressStyle())
                .disabled(!model.streaming && (model.selectedModel.isEmpty || model.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
                .accessibilityLabel(model.streaming ? "Stop" : "Send")
                .keyboardShortcut(.return, modifiers: .command)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
            .shadow(color: .black.opacity(scheme == .dark ? 0.35 : 0.08), radius: 16, y: 6)
        }
        .padding(.horizontal, Space.xl)
        .padding(.bottom, Space.lg)
        .padding(.top, Space.xs)
        .frame(maxWidth: 800)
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
        HStack(alignment: .top, spacing: Space.sm) {
            if message.role == "user" { Spacer(minLength: 64) }
            VStack(alignment: message.role == "user" ? .trailing : .leading, spacing: Space.xs) {
                bubble
                if hovered || streaming {
                    HStack(spacing: Space.sm) {
                        Button("Copy", action: onCopy)
                            .buttonStyle(.borderless)
                            .controlSize(.regular)
                        if let onRegenerate {
                            Button("Regenerate", action: onRegenerate)
                                .buttonStyle(.borderless)
                                .controlSize(.regular)
                        }
                    }
                    .font(.system(size: 12))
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
                .font(.system(size: 15))
                .textSelection(.enabled)
                .padding(.horizontal, Space.md)
                .padding(.vertical, Space.sm)
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        } else if message.content.isEmpty && streaming {
            VStack(alignment: .leading, spacing: Space.sm) {
                BlockBanner(started: Date(), playIntro: true)
                Text(phaseLabel)
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
            }
            .accessibilityLabel("Loading the model")
        } else {
            VStack(alignment: .leading, spacing: Space.xs) {
                MarkdownView(text: message.content)
                if streaming {
                    StreamTick()
                        .frame(width: 28, height: 18)
                }
            }
            .font(.system(size: 15))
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

struct StreamTick: View {
    var body: some View {
        FlowMark()
            .frame(width: 18, height: 18)
            .allowsHitTesting(false)
    }
}

/// Shown only when the engine has actually reported a figure.
struct LiveStatus: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let chips = items
        if chips.isEmpty {
            EmptyView()
        } else {
            HStack(spacing: Space.sm) {
                ForEach(chips, id: \.self) { chip in
                    Text(chip)
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                }
                if let resident = model.stats?.layersResident, let streamed = model.stats?.layersStreamed {
                    LayerStrip(resident: resident, streamed: streamed)
                } else if let resident = model.stats?.layersResident {
                    LayerStrip(resident: resident, streamed: nil)
                } else if let streamed = model.stats?.layersStreamed {
                    LayerStrip(resident: nil, streamed: streamed)
                }
                if let phase = model.generationPhase, let progress = phase.progress {
                    ProgressFraction(fraction: progress)
                        .frame(width: 72)
                }
            }
            .padding(.horizontal, Space.sm)
            .padding(.vertical, 6)
            .background(.regularMaterial, in: Capsule())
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
        if let rate = model.stats?.prefetchHitRate, rate.isFinite {
            lines.append("prefetch \(LiveNumber.decimal(rate, digits: 2))")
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

struct ProgressFraction: View {
    var fraction: Double
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.primary.opacity(0.10))
                Capsule()
                    .fill(Theme.accent(scheme))
                    .frame(width: geo.size.width * min(1, max(0, fraction)))
            }
        }
        .frame(height: 4)
        .accessibilityLabel("Progress \(Int((min(1, max(0, fraction)) * 100).rounded())) percent")
    }
}
