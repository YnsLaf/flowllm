"""HTTP API and the single page. Bound to 127.0.0.1 only."""

from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import hub, library
from .chat import ChatSession
from .jobs import Busy, JobRunner
from .settings import CACHE, SETTINGS_PATH, Settings

STATIC = Path(__file__).resolve().parent / "static"
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


class App:
    """State shared by every request."""

    def __init__(self, settings_path: Path = SETTINGS_PATH, chat: ChatSession | None = None, jobs: JobRunner | None = None):
        self.settings_path = settings_path
        self.settings = Settings.load(settings_path)
        self.chat = chat or ChatSession()
        self.jobs = jobs or JobRunner()
        self._lock = threading.Lock()

    # -- reads ------------------------------------------------------------
    def status(self) -> dict:
        import psutil

        memory = psutil.virtual_memory()
        job = self.jobs.current
        return {
            "ram_total": int(memory.total),
            "ram_available": int(memory.available),
            "swap_used": int(psutil.swap_memory().used),
            "chat": self.chat.status(),
            "job": job.to_json(tail=0) if job else None,
        }

    def models(self) -> dict:
        from ..backends import llamacpp
        from ..backends.gguf_files import scan

        prepared = library.scan_prepared(self.settings.model_dirs)
        return {
            "prepared": [entry.to_json() for entry in prepared],
            "gguf": [entry.to_json() for entry in scan(self.settings.model_dirs)],
            "mlx": _mlx_models(self.settings.model_dirs),
            "llamacpp": llamacpp.available(),
            "downloads": [entry.to_json() for entry in library.scan_downloads()],
            "suggested": library.SUGGESTED,
            "default_quant": self.settings.default_quant,
        }

    def known_model(self, path: str) -> bool:
        from ..backends.gguf_files import scan

        if any(entry.path == path for entry in library.scan_prepared(self.settings.model_dirs)):
            return True
        if any(entry["path"] == path for entry in _mlx_models(self.settings.model_dirs)):
            return True
        return any(entry.path == path for entry in scan(self.settings.model_dirs))

    # -- actions ----------------------------------------------------------
    def save_settings(self, changes: dict) -> dict:
        with self._lock:
            self.settings = self.settings.updated(changes)
            self.settings.save(self.settings_path)
        return self.settings.to_json()

    def start_prepare(self, repo: str, quant: str | None) -> dict:
        source = repo.strip()
        local = Path(source).expanduser()
        if local.is_dir() and (local / "config.json").is_file():
            name = _download_name(local)
        elif library.valid_repo(source):
            name = source
        else:
            raise ValueError("enter a Hugging Face repo id such as Qwen/Qwen2.5-0.5B-Instruct")
        quant = None if quant in (None, "", "none") else quant
        if quant not in (None, "int8", "int4"):
            raise ValueError("quant must be none, int8, or int4")
        out = library.target_dir(name, quant, CACHE)
        args = ["prepare", source, "--out", str(out), "--no-banner"]
        if quant:
            args += ["--quant", quant]
        return self._start("prepare", f"download + prepare {name} ({quant or 'float16'})", args)

    def start_bench(self, kind: str) -> dict:
        s = self.settings
        if kind == "mps-check":
            return self._start("bench", "mps-check", ["mps-check"])
        if kind not in ("quick", "full", "big", "big32"):
            raise ValueError("unknown benchmark")
        args = ["selftest", "--no-banner", "--repeats", str(s.bench_repeats), "--tokens", str(s.bench_tokens), "--dest", s.results_dir]
        if kind == "quick":
            args.append("--quick")
        if kind == "big":
            args.append("--big")
        if kind == "big32":
            args += ["--big", "32b"]
        if s.compare == "on":
            args.append("--compare")
        elif s.compare == "off":
            args.append("--no-compare")
        if s.airllm:
            args.append("--airllm")
        env = {"FLOWLLM_LLAMA_GGUF": s.llama_gguf} if s.llama_gguf else None
        title = {
            "quick": "self-test (0.5B only)",
            "full": "self-test (0.5B + 7B + Ollama + llama.cpp)",
            "big": "larger-than-RAM test (14B on flowllm, llama.cpp, Ollama)",
            "big32": "larger-than-RAM test (32B on flowllm, llama.cpp, Ollama)",
        }[kind]
        return self._start("bench", title, args, env)

    def _start(self, kind: str, title: str, args: list[str], env: dict | None = None) -> dict:
        if self.chat.state == "loading":
            raise Busy("wait until the chat model has loaded")
        # The chat model would take memory the job needs and skew a benchmark.
        self.chat.unload()
        return self.jobs.start(kind, title, args, env).to_json()

    def start_pull(self, repo: str, filename: str | None) -> dict:
        args = hub.pull_args(repo.strip(), filename or None)
        return self._start("download", f"download {repo.strip()}" + (f" ({filename})" if filename else ""), args)

    def delete_model(self, path: str) -> dict:
        if self.jobs.busy():
            raise Busy("a job is running; delete when it finishes")
        prepared = [entry.path for entry in library.scan_prepared(self.settings.model_dirs)]
        root = hub.removable_root(path, prepared)
        loaded = self.chat.model_path
        if loaded and Path(loaded).resolve().is_relative_to(root):
            self.chat.unload()
        return {"deleted": str(root), "freed_bytes": hub.remove(root)}

    def load_chat(self, path: str) -> dict:
        if self.jobs.busy():
            raise Busy("a job is running; chat is available when it finishes")
        if not self.known_model(path):
            raise ValueError("pick a prepared model from the list")
        self.chat.load(path, self.settings)
        return self.chat.status()


class Handler(BaseHTTPRequestHandler):
    app: App
    server_version = "flowllm-ui"

    def log_message(self, format, *args):  # noqa: A002 - signature from BaseHTTPRequestHandler
        return

    # -- routing ----------------------------------------------------------
    def do_GET(self):
        if not self._trusted():
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        routes = {
            "/api/status": lambda: self.app.status(),
            "/api/models": lambda: self.app.models(),
            "/api/settings": lambda: self.app.settings.to_json(),
            "/api/settings/defaults": lambda: Settings().to_json(),
            "/api/reports": lambda: library.list_reports(self.app.settings.results_dir),
            "/api/report": lambda: library.read_report(self.app.settings.results_dir, _one(query, "id")),
            "/api/job": lambda: self._job(_one(query, "id")),
            "/api/search": lambda: {"results": hub.search(_one(query, "q"), _one(query, "kind") or "mlx")},
            "/api/repo": lambda: hub.repo_details(_one(query, "id")),
        }
        if url.path in ("/", "/index.html"):
            return self._file(STATIC / "index.html", "text/html; charset=utf-8")
        if url.path in routes:
            return self._json_call(routes[url.path])
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if not self._trusted():
            return
        body = self._body()
        if body is None:
            return
        path = urlparse(self.path).path
        app = self.app
        routes = {
            "/api/settings": lambda: app.save_settings(body),
            "/api/prepare": lambda: app.start_prepare(str(body.get("repo") or ""), body.get("quant")),
            "/api/bench": lambda: app.start_bench(str(body.get("kind") or "")),
            "/api/job/stop": lambda: {"stopped": app.jobs.stop()},
            "/api/chat/load": lambda: app.load_chat(str(body.get("path") or "")),
            "/api/chat/unload": lambda: (app.chat.unload(), app.chat.status())[1],
            "/api/chat/stop": lambda: {"stopped": app.chat.stop()},
            "/api/pull": lambda: app.start_pull(str(body.get("repo") or ""), body.get("file")),
            "/api/models/delete": lambda: app.delete_model(str(body.get("path") or "")),
        }
        if path == "/api/chat/send":
            return self._chat(body)
        if path in routes:
            return self._json_call(routes[path])
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    # -- handlers ---------------------------------------------------------
    def _job(self, job_id: str) -> dict:
        job = self.app.jobs.get(int(job_id)) if job_id and job_id.isdigit() else self.app.jobs.current
        if job is None:
            return {"job": None}
        return {"job": job.to_json()}

    def _chat(self, body: dict) -> None:
        settings = self.app.settings
        history = [
            {"role": str(m.get("role")), "content": str(m.get("content") or "")}
            for m in body.get("messages") or []
            if m.get("role") in ("user", "assistant")
        ]
        if not history or history[-1]["role"] != "user":
            return self._send_json({"error": "send a user message"}, HTTPStatus.BAD_REQUEST)
        messages = ([{"role": "system", "content": settings.system_prompt}] if settings.system_prompt.strip() else []) + history
        try:
            stream = self.app.chat.reply(messages, settings.max_new_tokens, settings.temperature, settings.top_p)
            first = next(stream, "")
        except Exception as exc:
            return self._send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(first.encode("utf-8"))
            self.wfile.flush()
            for piece in stream:
                self.wfile.write(piece.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # The tab closed. Draining keeps the engine's worker thread from
            # blocking on a full queue.
            for _ in stream:
                pass
        except Exception as exc:
            self.wfile.write(f"\n\n[error: {exc}]".encode("utf-8"))

    # -- plumbing ---------------------------------------------------------
    def _trusted(self) -> bool:
        """Only this machine's browser, and no request forged by another site."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        allowed = host in _LOCAL_HOSTS
        if allowed and origin is not None:
            allowed = (urlparse(origin).hostname or "") in {"127.0.0.1", "localhost", "::1"}
        if not allowed:
            self._send_json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
        return allowed

    def _body(self) -> dict | None:
        if "application/json" not in (self.headers.get("Content-Type") or ""):
            self._send_json({"error": "send JSON"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return None
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send_json({"error": "bad JSON"}, HTTPStatus.BAD_REQUEST)
            return None
        if not isinstance(payload, dict):
            self._send_json({"error": "send a JSON object"}, HTTPStatus.BAD_REQUEST)
            return None
        return payload

    def _json_call(self, fn) -> None:
        try:
            self._send_json(fn())
        except Busy as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except OSError as exc:
            # Search and repo details need the network; say so plainly.
            self._send_json({"error": f"could not reach Hugging Face ({exc})"}, HTTPStatus.BAD_GATEWAY)

    def _send_json(self, payload, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path, kind: str) -> None:
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        # The page changes with the installed version; a cached copy would
        # talk to a newer server with old code.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def _mlx_models(directories: list[str]) -> list[dict]:
    try:
        from ..backends.mlx_stream import model_bytes, repo_name, scan_mlx
    except ImportError:
        return []
    return [
        {"name": repo_name(path), "path": str(path), "size_bytes": model_bytes(path)}
        for path in scan_mlx(directories)
    ]


def _download_name(snapshot: Path) -> str:
    """``.../models--Qwen--Qwen2.5-7B-Instruct/snapshots/<hash>`` -> the repo id."""
    if snapshot.parent.name == "snapshots" and snapshot.parent.parent.name.startswith("models--"):
        return snapshot.parent.parent.name[len("models--"):].replace("--", "/")
    return snapshot.name


def _one(query: dict, key: str) -> str:
    values = query.get(key) or [""]
    return values[0]


def make_server(port: int = 8642, app: App | None = None) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"app": app or App()})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


def serve(port: int = 8642, open_browser: bool = True, announce=None) -> None:
    """Run the page until Ctrl+C. ``announce(url)`` replaces the two printed lines."""
    app = App()
    server = make_server(port, app)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    if announce is not None:
        announce(url)
    else:
        print(f"flowllm ui  {url}")
        print("Ctrl+C stops it.")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.chat.unload()
        app.jobs.stop()
        server.server_close()
