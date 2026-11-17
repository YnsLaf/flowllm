import SwiftUI

struct CommandPalette: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openSettings) private var openSettings
    @State private var query = ""
    @State private var index = 0
    @FocusState private var focused: Bool

    var body: some View {
        VStack(spacing: 0) {
            palette
                .frame(width: 520)
                .padding(.top, 72)
            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.black.opacity(0.12))
        .onTapGesture { model.palettePresented = false }
    }

    private var palette: some View {
        let commands = filtered
        return VStack(spacing: 0) {
            TextField("Command", text: $query)
                .textFieldStyle(.plain)
                .font(.system(size: 15))
                .focused($focused)
                .padding(Space.md)
                .onSubmit { run(commands) }
            Hairline()
            ScrollView {
                VStack(spacing: 0) {
                    ForEach(Array(commands.enumerated()), id: \.element.id) { offset, command in
                        Button {
                            command.run()
                        } label: {
                            HStack {
                                Text(command.title)
                                    .font(.system(size: 13))
                                Spacer()
                                if !command.shortcut.isEmpty {
                                    Text(command.shortcut)
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundStyle(.secondary)
                                }
                            }
                            .padding(.horizontal, Space.md)
                            .padding(.vertical, 7)
                            .background(offset == index ? Color.primary.opacity(0.08) : Color.clear)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            .frame(maxHeight: 320)
        }
        .background {
            VisualEffect(material: .hudWindow, blending: .withinWindow)
        }
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Color.primary.opacity(0.12), lineWidth: 1))
        .shadow(color: Color.black.opacity(0.18), radius: 24, y: 12)
        .onAppear { focused = true }
        .onChange(of: query) { _, _ in index = 0 }
        .onKeyPress(.escape) {
            model.palettePresented = false
            return .handled
        }
        .onKeyPress(.upArrow) {
            index = max(0, index - 1)
            return .handled
        }
        .onKeyPress(.downArrow) {
            index = min(max(commands.count - 1, 0), index + 1)
            return .handled
        }
    }

    private var filtered: [PaletteCommand] {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let all = commands
        guard !needle.isEmpty else { return all }
        return all.filter { $0.title.localizedCaseInsensitiveContains(needle) || $0.group.localizedCaseInsensitiveContains(needle) }
    }

    private func run(_ commands: [PaletteCommand]) {
        guard commands.indices.contains(index) else { return }
        commands[index].run()
    }

    private var commands: [PaletteCommand] {
        var items: [PaletteCommand] = AppSection.allCases.map { section in
            PaletteCommand(id: section.rawValue, title: section.title, shortcut: section.shortcutLabel, group: "Navigate") {
                model.section = section
                model.palettePresented = false
            }
        }
        items.append(PaletteCommand(id: "new", title: "New chat", shortcut: "⌘N", group: "Chat") {
            model.palettePresented = false
            Task { await model.newChat() }
        })
        items.append(PaletteCommand(id: "stop", title: "Stop generation", shortcut: "⌘.", group: "Chat") {
            model.palettePresented = false
            Task { await model.stop() }
        })
        items.append(PaletteCommand(id: "again", title: "Regenerate", shortcut: "⌘R", group: "Chat") {
            model.palettePresented = false
            Task { await model.regenerate() }
        })
        items.append(PaletteCommand(id: "lookup", title: "Look up a model", shortcut: "", group: "Models") {
            model.section = .models
            model.palettePresented = false
            model.requestedFocus = .modelSearch
        })
        items.append(PaletteCommand(id: "settings", title: "Settings", shortcut: "⌘,", group: "App") {
            model.palettePresented = false
            openSettings()
        })
        items.append(PaletteCommand(id: "restart", title: "Restart engine", shortcut: "", group: "App") {
            model.palettePresented = false
            model.restartEngine()
        })
        return items
    }
}

struct PaletteCommand: Identifiable {
    var id: String
    var title: String
    var shortcut: String
    var group: String
    var run: () -> Void
}
