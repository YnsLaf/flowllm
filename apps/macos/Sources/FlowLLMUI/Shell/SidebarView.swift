import SwiftUI

enum SidebarPick: Hashable {
    case section(AppSection)
    case chat(String)
}

struct SidebarView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        @Bindable var model = model
        List(selection: selection) {
            Section {
                ForEach(AppSection.sidebar) { section in
                    Label(section.title, systemImage: section.symbol)
                        .tag(SidebarPick.section(section))
                }
            }
            if !model.visibleChats.isEmpty {
                Section("Recents") {
                    ForEach(model.visibleChats) { chat in
                        Label(chat.displayTitle, systemImage: "bubble.left")
                            .tag(SidebarPick.chat(chat.id))
                            .contextMenu {
                                Button("Rename") { model.renameTarget = chat.id }
                                Button("Delete", role: .destructive) { model.deleteTarget = chat.id }
                            }
                    }
                }
            }
        }
        .listStyle(.sidebar)
        .scrollContentBackground(.hidden)
        .symbolRenderingMode(.hierarchical)
        .searchable(text: $model.chatQuery, placement: .sidebar, prompt: "Search chats")
        .safeAreaInset(edge: .bottom, spacing: 0) {
            VStack(spacing: 0) {
                DownloadFooter()
                Button {
                    openSettings()
                } label: {
                    Label("Settings", systemImage: "gearshape")
                        .symbolRenderingMode(.hierarchical)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .buttonStyle(.borderless)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
            }
        }
    }

    private var selection: Binding<SidebarPick?> {
        Binding {
            if model.section == .chat, let id = model.selectedChatID {
                return .chat(id)
            }
            guard model.section != .settings else { return .section(.chat) }
            return .section(model.section)
        } set: { pick in
            switch pick {
            case .section(.chat):
                model.section = .chat
                model.selectedChatID = nil
            case .section(let section):
                model.section = section
            case .chat(let id):
                model.selectedChatID = id
                model.section = .chat
            case nil:
                break
            }
        }
    }
}
