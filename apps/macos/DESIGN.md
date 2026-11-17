# FlowLLM Mac design

The app should look like a system app on macOS 26 and later: Liquid Glass, standard controls, the user's accent color. If a screen could not ship in System Settings, Music, Notes, or Xcode, it is wrong.

## Translucency

- The window is not opaque. `isOpaque = false`, `backgroundColor = .clear`, a transparent title bar, and a hidden toolbar background.
- The desktop shows through the sidebar and the content. On macOS 26 the sidebar is the system floating glass sidebar; do not replace it with another material. The detail column samples the desktop with behind-window vibrancy. Primary buttons are `.buttonStyle(.glassProminent)`, `.controlSize(.large)`, and the system accent.
- `.containerBackground(.thinMaterial, for: .window)` where that placement exists.
- No hardcoded opaque fills: no `Color(white:)`, no `Color.black.opacity`, no custom grey card backgrounds. Reduce Transparency may use the system window background color.
- Do not draw a second material on top of the sidebar. `List` with `.sidebar` supplies it.

## Structure

- `NavigationSplitView` and a real `List` with `.listStyle(.sidebar)`. Selection is the system's. No custom row highlights.
- Titles live in the toolbar: `.navigationTitle`, and `.navigationSubtitle` on macOS 15+. Do not repeat a large heading in the content.
- Settings, Bench, Self-test, and Tune are `Form { Section { } }.formStyle(.grouped)`.
- Registry, reports, and downloads are `Table` columns, sortable where the value is comparable.
- Charts are Swift Charts, and only for a series the file actually contains.
- Settings is a `Settings` scene with tabs: General, Engine, Models, Appearance, About. The sidebar gear opens that window (⌘,).
- Engine state is a small toolbar item (dot and a word), not a full-width banner.
- The chat composer is a glass capsule. Suggestions are a row of glass chips. Messages stay within about 720 points, centered.
- Model search is `.searchable` in the toolbar. Download confirmation is a sheet.
- Empty states use `ContentUnavailableView`.

## Icons

- One SF Symbol style: hierarchical, regular weight, the size a sidebar `Label` already uses.
- Do not mix filled and outlined symbols in navigation.
- No monogram and no wordmark in the sidebar. The logo is not in this build.

## Accent

- Do not set a custom teal. Leave `.tint` alone so the user's accent color is used.
- Accent is the primary button and the system selection. Status and fit are secondary labels with a symbol, not colored capsules.

## Arrangement

- Default window 1200×780.
- Use the margins `Form`, `List`, and `Table` already apply. Do not float a narrow column of cards in an empty window.
- Spacing follows the 8-point grid already used by those controls. Do not invent a second grid of padded cards.

## Snapshots

Shots are the real window, composited over a colorful desktop, light and dark, for every screen. A flat grey field means the glass is not sampling the desktop.
