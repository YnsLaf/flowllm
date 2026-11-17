import SwiftUI

public struct RootView: View {
    public init() {}

    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme
    @FocusState private var focus: FocusField?

    public var body: some View {
        @Bindable var model = model
        ZStack {
            WindowBackground()
            NavigationSplitView {
                SidebarView(focus: $focus)
            } detail: {
                VStack(spacing: 0) {
                    if model.phase != .ready {
                        engineBanner
                    }
                    detail
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .navigationSplitViewStyle(.balanced)
            if model.palettePresented {
                CommandPalette()
            }
        }
        .background(WindowChrome())
        .tint(Theme.accent(scheme))
        .frame(minWidth: 880, minHeight: 600)
        .toolbar { toolbar }
        .onAppear { model.boot() }
        .onChange(of: model.requestedFocus) { _, field in
            if let field {
                focus = field
                model.requestedFocus = nil
            }
        }
        .sheet(isPresented: Binding(
            get: { model.downloadOffer != nil },
            set: { if !$0 { model.dismissOffer() } }
        )) {
            DownloadSheet()
        }
        .sheet(isPresented: Binding(
            get: { model.pendingWarning != nil },
            set: { if !$0 { model.pendingWarning = nil } }
        )) {
            WarningSheet()
        }
        .sheet(isPresented: Binding(
            get: { model.renameTarget != nil },
            set: { if !$0 { model.renameTarget = nil } }
        )) {
            RenameSheet()
        }
        .confirmationDialog(
            "Delete this chat?",
            isPresented: Binding(
                get: { model.deleteTarget != nil },
                set: { if !$0 { model.deleteTarget = nil } }
            ),
            titleVisibility: .visible
        ) {
            Button("Delete", role: .destructive) {
                if let id = model.deleteTarget {
                    model.deleteTarget = nil
                    Task { await model.deleteChat(id: id) }
                }
            }
            Button("Cancel", role: .cancel) { model.deleteTarget = nil }
        }
    }

    @ViewBuilder
    private var detail: some View {
        switch model.section {
        case .chat:
            ChatView(focus: $focus)
        case .models:
            ModelLibraryView(focus: $focus)
        case .images:
            ImageStudioView()
        case .bench:
            BenchView()
        case .reports:
            ReportsView()
        case .system:
            SystemView()
        }
    }

    @ToolbarContentBuilder
    private var toolbar: some ToolbarContent {
        ToolbarItem(placement: .principal) {
            Text(model.section.title)
                .font(.system(size: 13, weight: .semibold))
        }
        if model.section == .chat {
            ToolbarItem(placement: .primaryAction) {
                modelMenu
            }
            ToolbarItem(placement: .automatic) {
                Button("New Chat") { Task { await model.newChat() } }
            }
        }
    }

    private var modelMenu: some View {
        @Bindable var model = model
        return Picker("Model", selection: $model.selectedModel) {
            Text("No model").tag("")
            ForEach(model.catalog.local) { item in
                Text(item.pickerTitle).tag(item.ref)
            }
        }
        .pickerStyle(.menu)
        .frame(maxWidth: 280)
    }

    private var engineBanner: some View {
        HStack(alignment: .firstTextBaseline, spacing: Space.sm) {
            if model.phase == .starting {
                LogoProgressRing(fraction: nil, indeterminate: true)
                    .frame(width: 22, height: 22)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(model.phase == .starting ? "Starting the engine" : "The engine is not running")
                    .font(.system(size: 12, weight: .semibold))
                Text(model.engineError ?? model.commandLine)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .textSelection(.enabled)
            }
            Spacer()
            Button("Restart") { model.restartEngine() }
        }
        .padding(.horizontal, Space.md)
        .padding(.vertical, Space.xs)
        .background(.ultraThinMaterial)
    }
}

public struct FlowCommands: Commands {
    public var model: AppModel

    public init(model: AppModel) {
        self.model = model
    }

    public var body: some Commands {
        CommandGroup(replacing: .newItem) {
            Button("New Chat") { Task { await model.newChat() } }
                .keyboardShortcut("n", modifiers: .command)
        }
        CommandMenu("Chat") {
            Button("Stop") { Task { await model.stop() } }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(!model.streaming)
            Button("Regenerate") { Task { await model.regenerate() } }
                .keyboardShortcut("r", modifiers: .command)
            Button("Delete Chat") {
                model.deleteTarget = model.selectedChatID
            }
            .keyboardShortcut(.delete, modifiers: .command)
            .disabled(model.selectedChatID == nil)
        }
        CommandMenu("Navigate") {
            Button("Command Palette") { model.palettePresented.toggle() }
                .keyboardShortcut("k", modifiers: .command)
            Divider()
            Button("Chat") { model.section = .chat }
                .keyboardShortcut("1", modifiers: .command)
            Button("Models") { model.section = .models }
                .keyboardShortcut("2", modifiers: .command)
            Button("Images") { model.section = .images }
                .keyboardShortcut("3", modifiers: .command)
            Button("Bench") { model.section = .bench }
                .keyboardShortcut("4", modifiers: .command)
            Button("Reports") { model.section = .reports }
                .keyboardShortcut("5", modifiers: .command)
            Button("System") { model.section = .system }
                .keyboardShortcut("6", modifiers: .command)
        }
    }
}

struct RenameSheet: View {
    @Environment(AppModel.self) private var model
    @State private var title = ""

    var body: some View {
        VStack(alignment: .leading, spacing: Space.md) {
            Text("Rename")
                .font(.system(size: 15, weight: .semibold))
            TextField("Title", text: $title)
                .textFieldStyle(.roundedBorder)
            HStack {
                Spacer()
                Button("Cancel") { model.renameTarget = nil }
                    .keyboardShortcut(.cancelAction)
                Button("Save") {
                    if let id = model.renameTarget {
                        let next = title
                        model.renameTarget = nil
                        Task { await model.renameChat(id: id, title: next) }
                    }
                }
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(Space.lg)
        .frame(width: 360)
        .onAppear {
            title = model.conversations.first { $0.id == model.renameTarget }?.title ?? ""
        }
    }
}
