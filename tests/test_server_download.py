"""Download resolve, confirmation, progress, cancel, and resume.

The hub is not contacted. Metadata and the fetch are injected, and the
fake engine stands in for the HTTP path the app uses in CI.
"""

from __future__ import annotations

import subprocess
import threading
import time

import pytest
from starlette.testclient import TestClient

from flowllm.server.app import create_app
from flowllm.server.errors import Cancelled
from flowllm.server.hub import (
    FAKE_DOWNLOAD_BYTES,
    Aggregator,
    incomplete_bytes,
    parse_model_id,
    resolve_model,
    run_download,
)
from flowllm.server.jobs import Job
from flowllm.server.sse import parse
from flowllm.selftest import _GGUF

AUTH = {"Authorization": "Bearer secret"}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _files():
    return [
        {"path": "config.json", "bytes": 100, "etag": "c"},
        {"path": "model.safetensors", "bytes": 900, "etag": "m"},
    ]


def test_parse_registry_id_and_arbitrary_repo_and_file():
    repo, filename, _size = _GGUF["32b"]
    spec = parse_model_id(f"{repo}/{filename}")
    assert spec.repo == repo
    assert spec.file == filename
    assert spec.kind == "gguf"
    assert spec.documented_size == "19.85 GB"
    whole = parse_model_id("mlx-community/Qwen2.5-7B-Instruct-4bit")
    assert whole.repo == "mlx-community/Qwen2.5-7B-Instruct-4bit"
    assert whole.file is None
    assert whole.kind == "snapshot"
    prefixed = parse_model_id("mlx:mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit")
    assert prefixed.kind == "mlx"
    with pytest.raises(ValueError):
        parse_model_id("image:/tmp/already-here")


def test_resolve_sums_hub_sizes_and_counts_a_partial_file():
    def cached(repo, filename, etag):
        if filename == "model.safetensors":
            return 400, False
        return 100, True

    info = resolve_model("org/name", list_files=lambda repo, only: _files(), cached=cached)
    assert info["source"] == "hub"
    assert info["download_bytes"] == 1000
    assert info["cached_bytes"] == 500
    assert info["remaining_bytes"] == 500
    assert info["needs_download"] is True
    assert info["prepare_supported"] is True
    assert info["files"][1]["cached_bytes"] == 400
    assert info["files"][1]["complete"] is False
    assert info["fake"] is False


def test_resolve_does_not_invent_a_total_when_a_size_is_missing():
    files = [{"path": "config.json", "bytes": None, "etag": None}]
    info = resolve_model("org/name", list_files=lambda repo, only: files, cached=lambda *args: (0, False))
    assert info["download_bytes"] is None
    assert info["remaining_bytes"] is None
    assert info["files"][0]["bytes"] is None


def test_progress_speed_is_new_bytes_over_elapsed_and_ignores_the_cache():
    clock = Clock()
    agg = Aggregator(
        [{"path": "model.safetensors", "bytes": 1000, "cached_bytes": 400, "complete": False}],
        clock,
    )
    clock.t = 2.0
    assert agg.note("model.safetensors", 900, 1000)
    done, total, speed, fraction, label = agg.view()
    assert (done, total, label) == (900, 1000, "model.safetensors")
    assert speed == pytest.approx(250.0)
    assert fraction == pytest.approx(0.9)


def test_download_resumes_and_does_not_force_a_fresh_fetch(tmp_path):
    etag = "abc123"
    blob = tmp_path / "models--org--name" / "blobs"
    blob.mkdir(parents=True)
    (blob / f"{etag}.incomplete").write_bytes(b"x" * 40)
    assert incomplete_bytes("org/name", etag, cache_dir=tmp_path) == 40
    assert incomplete_bytes("org/name", None, cache_dir=tmp_path) == 0

    seen = {}

    def fetch(repo, filename, on_bytes):
        seen["repo"] = repo
        seen["filename"] = filename
        on_bytes("model.safetensors", 1000, 1000)
        return "/cache/org/name"

    def cached(repo, filename, etag_):
        if filename == "model.safetensors":
            return 400, False
        return 100, True

    events = []
    result = run_download(
        "org/name",
        on_event=events.append,
        cancel=_open(),
        list_files=lambda repo, only: _files(),
        cached=cached,
        fetch=fetch,
        clock=Clock(),
    )
    assert seen == {"repo": "org/name", "filename": None}
    assert result["path"] == "/cache/org/name"
    assert result["download_bytes"] == 1000
    progress = [event for event in events if event["type"] == "progress" and event["phase"] == "download"]
    assert progress[0]["bytes_done"] == 500
    assert progress[-1]["bytes_done"] == 1000
    assert progress[-1]["bytes_total"] == 1000
    assert progress[-1]["speed"] is None


def test_fetch_repo_keeps_resume_and_refuses_to_force(monkeypatch):
    import inspect

    from huggingface_hub import snapshot_download as real

    captured = {}

    def snapshot(repo_id, **kwargs):
        captured["repo"] = repo_id
        captured["kwargs"] = kwargs
        return "/snap"

    snapshot.__signature__ = inspect.signature(real)
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    from flowllm.server.hub import fetch_repo

    assert fetch_repo("org/name", None, lambda *args: None) == "/snap"
    assert captured["kwargs"].get("force_download") is False
    assert "resume_download" not in captured["kwargs"]


def test_cancel_during_fetch_does_not_prepare():
    cancel = _open()
    prepared = []

    def fetch(repo, filename, on_bytes):
        on_bytes("model.safetensors", 10, 1000)
        cancel.set()
        on_bytes("model.safetensors", 20, 1000)
        return "/nope"

    with pytest.raises(Cancelled):
        run_download(
            "org/name",
            on_event=lambda event: None,
            cancel=cancel,
            prepare=True,
            list_files=lambda repo, only: _files(),
            cached=lambda *args: (0, False),
            fetch=fetch,
            prepare_fn=lambda *args: prepared.append(args),
            clock=Clock(),
        )
    assert prepared == []


def test_prepare_is_chained_on_the_local_snapshot_after_the_download():
    def fetch(repo, filename, on_bytes):
        on_bytes("model.safetensors", 900, 900)
        return "/cache/snap"

    seen = {}

    def prepare_fn(source, out, quant, on_shard):
        seen["source"] = source
        seen["quant"] = quant
        on_shard(0, 1, "layer_000")
        on_shard(1, 1, "done")

        class Report:
            class manifest:
                quant = "int4"
                num_hidden_layers = 2

            elapsed_s = 1.5
            weight_bytes = 10
            directory_bytes = 12
            source_bytes = 900
            peak_rss_bytes = 20
            max_held_bytes = 8
            shards_written = 1
            shards_skipped = 1
            shards_rewritten = 0

        return Report()

    events = []
    result = run_download(
        "org/name",
        on_event=events.append,
        cancel=_open(),
        prepare=True,
        quant="int4",
        list_files=lambda repo, only: _files(),
        cached=lambda *args: (0, False),
        fetch=fetch,
        prepare_fn=prepare_fn,
        clock=Clock(),
    )
    assert seen["source"] == "/cache/snap"
    assert seen["quant"] == "int4"
    assert result["prepare"]["quant"] == "int4"
    assert result["prepare"]["shards_written"] == 1
    assert result["prepare"]["elapsed_s"] == 1.5
    assert any(event.get("phase") == "prepare" and event.get("label") == "layer_000" for event in events)


def test_gguf_prepare_is_refused_before_a_fetch():
    def fetch(*args):
        raise AssertionError("should not fetch")

    with pytest.raises(ValueError):
        run_download(
            next(f"{repo}/{name}" for _key, (repo, name, _size) in _GGUF.items()),
            on_event=lambda event: None,
            cancel=_open(),
            prepare=True,
            list_files=lambda repo, only: [{"path": only, "bytes": 10, "etag": None}],
            cached=lambda *args: (0, False),
            fetch=fetch,
        )


def test_endpoint_refuses_without_confirmed_true(tmp_path):
    calls = []

    class Hub:
        def resolve(self, model_id):
            calls.append(("resolve", model_id))
            raise AssertionError("resolve")

        def download(self, *args, **kwargs):
            calls.append("download")
            raise AssertionError("download")

    client = _client(tmp_path, fake=True, hub=Hub())
    for body in (
        {"id": "org/name"},
        {"id": "org/name", "confirmed": False},
        {"id": "org/name", "confirmed": "true"},
        {"id": "org/name", "confirmed": 1},
    ):
        response = client.post("/v1/models/download", headers=AUTH, json=body)
        assert response.status_code == 400
        assert response.json()["error"] == "download refused until confirmed is true"
    assert calls == []


def test_fake_resolve_and_download_are_labeled_and_do_not_invent_a_speed(tmp_path):
    client = _client(tmp_path, fake=True)
    info = client.get("/v1/models/resolve", headers=AUTH, params={"id": "org/name"}).json()
    assert info["fake"] is True
    assert info["source"] == "fake"
    assert info["download_bytes"] == FAKE_DOWNLOAD_BYTES
    assert [item["path"] for item in info["files"]] == ["config.json", "model.safetensors"]
    gguf = client.get(
        "/v1/models/resolve",
        headers=AUTH,
        params={"id": "bartowski/Qwen2.5-32B-Instruct-GGUF/Qwen2.5-32B-Instruct-Q4_K_M.gguf"},
    ).json()
    assert gguf["download_bytes"] is None
    assert gguf["documented_size"] == "19.85 GB"
    assert gguf["prepare_supported"] is False

    started = client.post("/v1/models/download", headers=AUTH, json={"id": "org/name", "confirmed": True, "prepare": True, "quant": "int4"})
    assert started.status_code == 202
    events = _wait(client, started.json()["id"])
    progress = [event for event in events if event["type"] == "progress" and event["phase"] == "download"]
    assert progress[-1]["bytes_done"] == FAKE_DOWNLOAD_BYTES
    assert progress[-1]["bytes_total"] == FAKE_DOWNLOAD_BYTES
    assert progress[-1]["speed"] is None
    assert progress[-1]["fake"] is True
    result = next(event for event in events if event["type"] == "result")
    assert result["fake"] is True
    assert result["prepare"]["quant"] == "int4"
    assert events[-1]["type"] == "done"


def test_prepare_true_on_a_gguf_does_not_start_a_job(tmp_path):
    client = _client(tmp_path, fake=True)
    response = client.post(
        "/v1/models/download",
        headers=AUTH,
        json={
            "id": "bartowski/Qwen2.5-32B-Instruct-GGUF/Qwen2.5-32B-Instruct-Q4_K_M.gguf",
            "confirmed": True,
            "prepare": True,
        },
    )
    assert response.status_code == 400
    assert "safetensors" in response.json()["error"]


def test_job_cancel_kills_a_running_download(tmp_path):
    hold = threading.Event()
    started = threading.Event()

    class Hub:
        def resolve(self, model_id):
            return {
                "prepare_supported": True,
                "prepare_reason": None,
                "download_bytes": 1000,
                "fake": False,
            }

        def download(self, model_id, *, on_event, cancel, prepare, quant):
            on_event(
                {
                    "type": "progress",
                    "phase": "download",
                    "fraction": 0.1,
                    "label": "model.safetensors",
                    "bytes_done": 100,
                    "bytes_total": 1000,
                    "speed": 50.0,
                }
            )
            started.set()
            hold.wait(5)
            if cancel.is_set():
                raise Cancelled()
            return {"id": model_id, "fake": False}

    client = _client(tmp_path, fake=False, hub=Hub())
    response = client.post("/v1/models/download", headers=AUTH, json={"id": "org/name", "confirmed": True})
    job_id = response.json()["id"]
    assert started.wait(5)
    assert client.post(f"/v1/jobs/{job_id}/cancel", headers=AUTH).status_code == 200
    hold.set()
    events = _wait(client, job_id)
    assert events[-1] == {"type": "error", "message": "cancelled"}


def test_cancel_kills_the_process_group():
    proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
    job = Job("download")
    job.proc = proc
    try:
        job.cancel()
        proc.wait(timeout=2)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode is not None


def test_remote_prepare_requires_confirmation(tmp_path):
    client = _client(tmp_path, fake=True)
    refused = client.post("/v1/models/prepare", headers=AUTH, json={"id": "org/name", "quant": "int4"})
    assert refused.status_code == 400
    assert "confirmed" in refused.json()["error"]
    accepted = client.post(
        "/v1/models/prepare",
        headers=AUTH,
        json={"path": str(tmp_path), "quant": "int8"},
    )
    # tmp_path is a local directory, so no download and no confirmation.
    assert accepted.status_code == 202


def _open():
    event = threading.Event()
    return event


def _client(tmp_path, *, fake: bool, hub=None):
    app = create_app(
        token="secret",
        fake_engine=fake,
        chats_dir=tmp_path / "chats",
        report_dirs=[tmp_path / "reports"],
        model_dirs=[str(tmp_path / "models")],
        hub_override=hub,
    )
    return TestClient(app)


def _wait(client, job_id: str) -> list[dict]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        events = parse(client.get(f"/v1/jobs/{job_id}/events", headers=AUTH).text)
        if events and events[-1]["type"] in {"done", "error"}:
            return events
        time.sleep(0.02)
    raise AssertionError("job did not finish")
