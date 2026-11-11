"""The local web page: settings, model scan, reports, and the HTTP API."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import pytest
import torch

from flowllm.prepare import prepare
from flowllm.webui import library
from flowllm.webui.chat import ChatSession
from flowllm.webui.server import App, make_server
from flowllm.webui.settings import Settings, parse_size

from .helpers import save_tiny_qwen


# -- settings -----------------------------------------------------------------
def test_settings_round_trip_and_reject_bad_values(tmp_path):
    path = tmp_path / "ui.json"
    saved = Settings().updated({"max_ram": "6GB", "kv_bits": "8", "low_memory": "true", "model_dirs": "a\n\nb"})
    saved.save(path)
    loaded = Settings.load(path)
    assert loaded.max_ram == "6GB"
    assert loaded.kv_bits == 8
    assert loaded.low_memory is True
    assert loaded.model_dirs == ["a", "b"]
    for bad in ({"dtype": "int3"}, {"max_ram": "lots"}, {"temperature": 5}, {"max_layers": "two"}, {"bench_repeats": 0}):
        with pytest.raises(ValueError):
            Settings().updated(bad)


def test_engine_kwargs_turn_empty_fields_into_automatic():
    kwargs = Settings().engine_kwargs()
    assert kwargs["device"] is None and kwargs["dtype"] is None
    assert kwargs["max_ram_bytes"] is None and kwargs["max_resident_layers"] is None
    capped = Settings().updated({"max_ram": "1.5GB", "max_layers": "0", "low_memory": True}).engine_kwargs()
    assert capped["max_ram_bytes"] == int(1.5 * 1024**3)
    assert capped["max_resident_layers"] == 0
    assert capped["kv_bits"] == 8
    assert parse_size("") is None


def test_a_broken_settings_file_falls_back_to_defaults(tmp_path):
    path = tmp_path / "ui.json"
    path.write_text("{not json", encoding="utf-8")
    assert Settings.load(path) == Settings()


# -- library ------------------------------------------------------------------
def test_scan_finds_prepared_models_one_level_down(tmp_path):
    source = tmp_path / "hf"
    save_tiny_qwen(source)
    prepare(source, tmp_path / "cache" / "models" / "tiny-int8", quant="int8", storage_dtype=torch.float32)
    prepare(source, tmp_path / "cache" / "tiny-fp", storage_dtype=torch.float32)
    found = library.scan_prepared([str(tmp_path / "cache"), str(tmp_path / "missing")])
    assert sorted(entry.name for entry in found) == ["tiny-fp", "tiny-int8"]
    quant = {entry.name: entry.quant for entry in found}
    assert quant == {"tiny-fp": None, "tiny-int8": "int8"}
    assert all(entry.size_bytes > 0 and entry.layers == 2 for entry in found)


def test_scan_downloads_reads_the_hub_layout(tmp_path):
    snapshot = tmp_path / "models--Qwen--Tiny" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}), encoding="utf-8"
    )
    speech = tmp_path / "models--openai--whisper" / "snapshots" / "abc"
    speech.mkdir(parents=True)
    (speech / "config.json").write_text(json.dumps({"architectures": ["WhisperForConditionalGeneration"]}), encoding="utf-8")
    (tmp_path / "models--Qwen--Tiny" / "blobs").mkdir()
    (tmp_path / "models--Qwen--Tiny" / "blobs" / "x").write_bytes(b"1234")
    (tmp_path / "models--Broken" / "snapshots" / "abc").mkdir(parents=True)
    found = library.scan_downloads(tmp_path)
    assert [(e.name, e.model_type, e.size_bytes) for e in found] == [("Qwen/Tiny", "qwen2", 4)]


def test_a_snapshot_source_reads_as_its_repo():
    path = "/u/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae5"
    assert library._repo_name(path) == "Qwen/Qwen2.5-0.5B-Instruct"
    assert library._repo_name("Qwen/Qwen2.5-7B-Instruct") == "Qwen/Qwen2.5-7B-Instruct"


def test_repo_ids_and_target_dirs():
    assert library.valid_repo("Qwen/Qwen2.5-0.5B-Instruct")
    for bad in ("", "Qwen", "../etc/passwd", "a/b/c", "/abs/path", "Qwen/..x/.."):
        assert not library.valid_repo(bad)
    target = library.target_dir("Qwen/Qwen2.5-7B-Instruct", "int4", library.Path("/c"))
    assert str(target) == "/c/models/Qwen2.5-7B-Instruct-int4"


def test_reports_become_rows(tmp_path):
    folder = tmp_path / "mac-1"
    folder.mkdir()
    steps = [
        {"name": "prepare 0.5b-fp16", "status": "skipped"},
        {"name": "bench 0.5b-fp16", "status": "ok", "bench": {"tokens_per_second": 70.0, "ttft_seconds": 0.02, "placement": {"vram": 26, "ram": 0, "disk": 0}, "text": " A\x1b[0m transformer"}},
        {"name": "quality 0.5b-int8", "status": "ok", "agreement": 1.0, "cosine": 0.99},
        {"name": "bench 7b-int8", "status": "failed", "error": "RuntimeError: boom\nTraceback ..."},
    ]
    environment = {"chip": "Apple M5", "macos": "ProductName:\t\tmacOS\nProductVersion:\t\t27.0.1", "torch": "2.15.0", "device": "mps"}
    payload = {"steps": steps, "repeats": 3, "tokens": 16, "environment": environment}
    (folder / "results.json").write_text(json.dumps(payload), encoding="utf-8")
    assert [r["id"] for r in library.list_reports(str(tmp_path))] == ["mac-1"]
    report = library.read_report(str(tmp_path), "mac-1")
    assert report["machine"] == "Apple M5, macOS 27.0.1, torch 2.15.0, mps"
    names = [row["name"] for row in report["rows"]]
    assert names == ["bench 0.5b-fp16", "quality 0.5b-int8", "bench 7b-int8"]
    assert report["rows"][0]["text"] == "A transformer"
    assert report["rows"][1]["agreement"] == 1.0
    assert report["rows"][2]["error"] == "RuntimeError: boom"
    with pytest.raises(ValueError):
        library.read_report(str(tmp_path), "../x")


# -- HTTP ---------------------------------------------------------------------
class _FakeEngine:
    def __init__(self, path, on_step=None, settings=None):
        self.path = path
        self.settings = settings
        self.closed = False
        self.messages = None
        if on_step:
            on_step(1, 1, "ready")

    def stream(self, messages, max_new_tokens, temperature, top_p):
        self.messages = messages
        yield from ("Hello", " there")

    def info(self):
        return {"backend": "fake", "device": "cpu", "dtype": "float32", "in_memory": 2, "on_disk": 0}

    def count_tokens(self, text):
        return len(text.split())

    def close(self):
        self.closed = True


@pytest.fixture
def served(tmp_path):
    source = tmp_path / "hf"
    save_tiny_qwen(source)
    prepared = tmp_path / "cache" / "tiny"
    prepare(source, prepared, storage_dtype=torch.float32)
    app = App(settings_path=tmp_path / "ui.json", chat=ChatSession(factory=_FakeEngine))
    app.settings = app.settings.updated({"model_dirs": [str(tmp_path / "cache")], "results_dir": str(tmp_path / "results")})
    server = make_server(0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base, app, prepared
    server.shutdown()
    server.server_close()


def _call(base, path, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read().decode()
            kind = response.headers.get("Content-Type", "")
            return response.status, json.loads(raw) if "json" in kind else raw
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode() or "{}")


def test_page_and_status_are_served(served):
    base, _app, _prepared = served
    status, page = _call(base, "/")
    assert status == 200 and "<title>flowllm</title>" in page
    status, payload = _call(base, "/api/status")
    assert status == 200 and payload["chat"]["state"] == "empty" and payload["ram_total"] > 0


def test_models_settings_and_validation(served):
    base, app, prepared = served
    status, models = _call(base, "/api/models")
    assert status == 200 and [m["path"] for m in models["prepared"]] == [str(prepared)]
    status, saved = _call(base, "/api/settings", {"temperature": 0.2})
    assert status == 200 and saved["temperature"] == 0.2 and app.settings.temperature == 0.2
    status, error = _call(base, "/api/settings", {"temperature": 9})
    assert status == 400 and "temperature" in error["error"]
    status, error = _call(base, "/api/prepare", {"repo": "../../etc", "quant": "int4"})
    assert status == 400
    status, error = _call(base, "/api/chat/load", {"path": "/etc"})
    assert status == 400


def test_chat_loads_streams_and_unloads(served):
    base, app, prepared = served
    status, _ = _call(base, "/api/chat/load", {"path": str(prepared)})
    assert status == 200
    for _ in range(100):
        if app.chat.state == "ready":
            break
        time.sleep(0.02)
    assert app.chat.state == "ready"
    assert app.chat.engine.settings.kv_bits == 16
    status, text = _call(base, "/api/chat/send", {"messages": [{"role": "user", "content": "hi"}]})
    assert status == 200 and text == "Hello there"
    assert app.chat.last_stats["tokens"] == 2
    assert app.chat.engine.messages[0]["role"] == "system"
    status, error = _call(base, "/api/chat/send", {"messages": []})
    assert status == 400
    engine = app.chat.engine
    _call(base, "/api/chat/unload", {})
    assert app.chat.state == "empty" and engine.closed


def test_a_job_runs_and_unloads_the_chat_model(served):
    base, app, prepared = served
    _call(base, "/api/chat/load", {"path": str(prepared)})
    for _ in range(100):
        if app.chat.state == "ready":
            break
        time.sleep(0.02)
    status, job = _call(base, "/api/bench", {"kind": "mps-check"})
    assert status == 200 and job["running"]
    assert app.chat.state == "empty"
    status, busy = _call(base, "/api/bench", {"kind": "quick"})
    assert status == 409
    for _ in range(600):
        _, payload = _call(base, f"/api/job?id={job['id']}")
        if not payload["job"]["running"]:
            break
        time.sleep(0.1)
    finished = payload["job"]
    assert finished["returncode"] is not None
    assert any("mps" in line.lower() or "metal" in line.lower() for line in finished["log"])


def test_other_hosts_and_origins_are_refused(served):
    base, _app, _prepared = served
    status, _ = _call(base, "/api/status", headers={"Host": "evil.example"})
    assert status == 403
    status, _ = _call(base, "/api/bench", {"kind": "quick"}, headers={"Origin": "https://evil.example"})
    assert status == 403
    request = urllib.request.Request(base + "/api/bench", data=b'{"kind":"quick"}', headers={"Content-Type": "text/plain"})
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request, timeout=10)
    assert caught.value.code == 415


# -- hub: search, sizes, pull, delete -----------------------------------------
class _Sibling:
    def __init__(self, name, size):
        self.rfilename, self.size = name, size


class _Model:
    def __init__(self, repo, tags, files=(), pipeline="text-generation"):
        self.id, self.tags, self.pipeline_tag = repo, tags, pipeline
        self.downloads, self.likes = 1200, 7
        self.siblings = [_Sibling(name, size) for name, size in files]


class _FakeHub:
    def __init__(self):
        self.calls = []

    def list_models(self, **kwargs):
        self.calls.append(kwargs)
        return [_Model("mlx-community/Tiny-4bit", ["mlx"]), _Model("someone/Tiny-GGUF", ["gguf"])]

    def model_info(self, repo, files_metadata=False):
        return _Model(repo, ["gguf"], [
            ("tiny-Q8_0.gguf", 900), ("tiny-Q4_K_M.gguf", 500), ("README.md", 10),
            ("big-00001-of-00002.gguf", 700), ("big-00002-of-00002.gguf", 700),
        ])


def test_search_asks_the_hub_for_the_format_and_summarises():
    from flowllm.webui import hub

    api = _FakeHub()
    results = hub.search("  tiny ", "mlx", api=api)
    assert api.calls[0]["search"] == "tiny" and api.calls[0]["filter"] == "mlx" and api.calls[0]["sort"] == "downloads"
    assert [r["kind"] for r in results] == ["mlx", "gguf"]
    assert results[0] == {"repo": "mlx-community/Tiny-4bit", "downloads": 1200, "likes": 7, "pipeline": "text-generation", "kind": "mlx"}
    assert hub.search("", "mlx", api=api) == []
    hub.search("tiny", "all", api=api)
    assert api.calls[-1]["filter"] is None
    with pytest.raises(ValueError):
        hub.search("tiny", "exe", api=api)


def test_repo_details_list_loadable_gguf_files_smallest_first():
    from flowllm.webui import hub

    details = hub.repo_details("someone/Tiny-GGUF", api=_FakeHub())
    assert details["kind"] == "gguf"
    assert [f["file"] for f in details["gguf_files"]] == ["tiny-Q4_K_M.gguf", "big-00001-of-00002.gguf", "tiny-Q8_0.gguf"]
    assert details["total_bytes"] == 2810
    with pytest.raises(ValueError):
        hub.repo_details("../etc", api=_FakeHub())


def test_pull_arguments_are_validated():
    from flowllm.webui import hub

    assert hub.pull_args("mlx-community/Tiny-4bit", None) == ["pull", "mlx-community/Tiny-4bit", "--no-banner"]
    assert hub.pull_args("someone/Tiny-GGUF", "tiny-Q4_K_M.gguf")[-2:] == ["--file", "tiny-Q4_K_M.gguf"]
    for repo, name in (("nope", None), ("a/b", "../x.gguf"), ("a/b", "weights.bin"), ("a/b", "dir/x.gguf")):
        with pytest.raises(ValueError):
            hub.pull_args(repo, name)


def test_only_hub_repos_and_listed_prepared_folders_can_be_removed(tmp_path):
    from flowllm.webui import hub

    cache = tmp_path / "hub"
    snapshot = cache / "models--mlx-community--Tiny-4bit" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"12345")
    assert hub.removable_root(str(snapshot), [], hub=cache) == (cache / "models--mlx-community--Tiny-4bit").resolve()
    assert hub.removable_root(str(snapshot / "model.safetensors"), [], hub=cache).name == "models--mlx-community--Tiny-4bit"
    outside = tmp_path / "ollama" / "blobs" / "sha256-1"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"x")
    for bad in (str(outside), str(cache), str(tmp_path), "/"):
        with pytest.raises(ValueError):
            hub.removable_root(bad, [], hub=cache)
    assert hub.remove(cache / "models--mlx-community--Tiny-4bit") == 5
    assert not snapshot.exists()


def test_delete_endpoint_removes_a_listed_prepared_model(served):
    base, app, prepared = served
    status, error = _call(base, "/api/models/delete", {"path": "/etc"})
    assert status == 400 and prepared.exists()
    status, done = _call(base, "/api/models/delete", {"path": str(prepared)})
    assert status == 200 and done["freed_bytes"] > 0
    assert not prepared.exists()


def test_stop_ends_an_answer_early(served):
    base, app, prepared = served

    class _Slow(_FakeEngine):
        def stream(self, messages, max_new_tokens, temperature, top_p):
            for index in range(200):
                time.sleep(0.01)
                yield f"w{index} "

    app.chat = ChatSession(factory=_Slow)
    app.chat.load(str(prepared), app.settings)
    for _ in range(100):
        if app.chat.state == "ready":
            break
        time.sleep(0.02)
    assert _call(base, "/api/chat/stop", {})[1] == {"stopped": False}
    result = {}
    worker = threading.Thread(target=lambda: result.update(text=_call(base, "/api/chat/send", {"messages": [{"role": "user", "content": "hi"}]})[1]))
    worker.start()
    time.sleep(0.15)
    assert _call(base, "/api/chat/stop", {})[1] == {"stopped": True}
    worker.join(timeout=5)
    assert 0 < len(result["text"].split()) < 200


def test_search_route_reports_network_trouble(served, monkeypatch):
    base, _app, _prepared = served

    def offline(query, kind="mlx", limit=24, api=None):
        raise OSError("no route to host")

    monkeypatch.setattr("flowllm.webui.hub.search", offline)
    status, error = _call(base, "/api/search?q=qwen&kind=mlx")
    assert status == 502 and "Hugging Face" in error["error"]
