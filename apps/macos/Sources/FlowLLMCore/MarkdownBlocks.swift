import Foundation

enum MarkdownBlock: Equatable, Sendable {
    case heading(Int, String)
    case paragraph(String)
    case code(language: String?, text: String)
    case list([String])
}

/// A small block splitter for chat bubbles.
///
/// Fenced code is pulled out so it can be drawn in SF Mono with a copy
/// button. The remaining text is left as Markdown for `AttributedString`,
/// which already handles emphasis and inline code on macOS 14.
enum MarkdownBlocks {
    static func parse(_ text: String) -> [MarkdownBlock] {
        var blocks: [MarkdownBlock] = []
        var paragraph: [String] = []
        var list: [String] = []
        var fence: (language: String?, lines: [String])?
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)

        func flushParagraph() {
            let joined = paragraph.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            paragraph.removeAll()
            if !joined.isEmpty { blocks.append(.paragraph(joined)) }
        }

        func flushList() {
            if !list.isEmpty {
                blocks.append(.list(list))
                list.removeAll()
            }
        }

        for line in lines {
            if let open = fence {
                if line.trimmingCharacters(in: .whitespaces) == "```" {
                    blocks.append(.code(language: open.language, text: open.lines.joined(separator: "\n")))
                    fence = nil
                } else {
                    fence?.lines.append(line)
                }
                continue
            }
            if line.hasPrefix("```") {
                flushParagraph()
                flushList()
                let language = String(line.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                fence = (language.isEmpty ? nil : language, [])
                continue
            }
            if line.trimmingCharacters(in: .whitespaces).isEmpty {
                flushParagraph()
                flushList()
                continue
            }
            if let heading = heading(line) {
                flushParagraph()
                flushList()
                blocks.append(heading)
                continue
            }
            if let item = listItem(line) {
                flushParagraph()
                list.append(item)
                continue
            }
            flushList()
            paragraph.append(line)
        }
        if let open = fence {
            blocks.append(.code(language: open.language, text: open.lines.joined(separator: "\n")))
        }
        flushParagraph()
        flushList()
        return blocks
    }

    private static func heading(_ line: String) -> MarkdownBlock? {
        var level = 0
        for character in line {
            if character == "#" { level += 1 } else { break }
        }
        guard level > 0, level <= 3, line.dropFirst(level).first == " " else { return nil }
        let text = line.dropFirst(level + 1).trimmingCharacters(in: .whitespaces)
        return .heading(level, String(text))
    }

    private static func listItem(_ line: String) -> String? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") {
            return String(trimmed.dropFirst(2))
        }
        return nil
    }
}
