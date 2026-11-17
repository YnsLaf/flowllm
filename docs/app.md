# FlowLLM for macOS

A native macOS app (macOS 14, Swift 6) that talks to `flowllm serve` on `127.0.0.1`. The first launch passes `--fake-engine`, so it can be tried without downloading a model. The mark in the window is a placeholder rounded rectangle. The real logo is not in this build.

## Build and run

From the repo on your Mac, with Xcode's Swift 6 (Xcode 16 or newer):

```bash
cd ~/FlowLLM/repo
git fetch origin
git switch cursor/macos-app-8088
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade "pip>=23" "setuptools>=64" wheel
pip install -e '.[app]'
cd apps/macos
make app
open build/FlowLLM.app
```

`make app` compiles the Swift package and wraps it as `apps/macos/build/FlowLLM.app`. It does not download a model and it does not fetch Swift packages: the package has no dependencies.

`pip install -e '.[app]'` does download Python packages. The `app` extra is Starlette and Uvicorn, which `flowllm serve` needs. This page does not state a byte size for that install. Skip the venv steps if `~/FlowLLM/repo/.venv` already exists, and run `pip install -e '.[app]'` in it if `flowllm serve` reports that the extra is missing.

The app starts:

```text
~/FlowLLM/repo/.venv/bin/python -m flowllm serve --no-banner --port 0 --token <redacted> --fake-engine
```

Stdin is a pipe the app keeps open. The server exits when that pipe closes, which is how quit is supposed to work. The token is random and is not shown.

Settings → Engine can turn `--fake-engine` off. That is the real engine. Chat, self-test, tune, bench, and image jobs can then download weights. The model library calls `GET /v1/models/resolve` and shows `download_bytes` before it will send `confirmed: true`. A registry phrase such as `19.85 GB` is shown as the server's text and is not turned into a byte count. With `--fake-engine`, a checkpoint-shaped id resolves to the server's 1152-byte fixture (`"fake": true`). The sheet says so. Speeds in that mode stay an em dash because the server sends null.

If macOS blocks the app the first time you open a copy that was downloaded as a zip, use the copy you built with `make app`. This round does not notarize or ship a release.

## What you can do

Chat, the model library (resolve, confirm, download, optional prepare int4/int8, resume of a confirmed download after relaunch), images, self-test / tune / bench, reports, and the system page. Reports print numbers with the spelling stored in the JSON. A chart is drawn only for a numeric series the file actually contains.

The sidebar mark is a neutral “F” monogram until a logo exists. The Dock icon is still a plain rounded square.

## Windows and materials

The window uses a transparent title bar with `fullSizeContentView`, so the sidebar runs under the traffic lights. The window background is `NSVisualEffectView` with the under-window material and behind-window blending, which is the role Apple's Human Interface Guidelines give that material. The command palette uses the HUD material with in-window blending, over the document rather than the desktop. Reduce Transparency replaces the window material with a flat fill. Reduce Motion leaves the placeholder still.

The sidebar is a source list (`NavigationSplitView`, `.sidebar`), the same structure as NetNewsWire's sidebar and Mail: the thing you come back to (a chat) lives in the list, with a context menu for rename and delete. CodeEdit's workspace window is the reference for the transparent title bar and `fullSizeContentView`; the app does not use CodeEdit's window controller. Ice's `VisualEffectView` is the reference for wrapping `NSVisualEffectView` and setting `material`, `blendingMode`, and `isEmphasized`. This window uses `.followsWindowActiveState` so an inactive window quiets down; Ice forces `.active` because a menu bar has no key window. The command palette filters a short list by substring, which is the simple half of Maccy's search (exact match) inside a material panel. Loop is the reference for keeping the accent to one colour and not adding chrome.

## Known gaps

- The logo is not drawn. The placeholder is temporary.
- Screen snapshots are written by `swift test` to `apps/macos/build/snapshots/` and uploaded as the `flowllm-snapshots` artifact. Each PNG is named `<screen>-light.png` or `<screen>-dark.png` for `chat-empty`, `chat-thread`, `models`, `models-confirm`, `images`, `bench`, `selftest`, `tune`, `jobs`, `reports`, `system`, `settings`, and `palette`. The footer on each image says the figures are a layout fixture, not measurements. The built app is the `FlowLLM-app` artifact.
- Settings is in the sidebar and on the system Settings menu (⌘,). Self-test, Tune, and Downloads are their own sidebar pages. The models folder is passed as `FLOWLLM_MODELS` the next time the engine starts. A memory budget, when typed, only caps the fit badge.
- Self-test, tune, bench, and image jobs warn that they can download, then start. They do not resolve a byte total first, because those routes do not name a single file the way `/v1/models/resolve` does. `big` sends `size` of `14b`, `32b`, or `moe`.
- A download's path is whatever the job result reports. Resolve does not include a destination path.
- One tool job at a time. A confirmed download can run beside it.
- Resume posts the same confirmed download again after a relaunch. The hub continues an `.incomplete` file. The old job id dies with the process.
