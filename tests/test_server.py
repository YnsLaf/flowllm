"""HTTP contract for `flowllm serve`, using the fake engine so nothing is downloaded."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from flowllm.server.app import create_app
from flowllm.server.parent import should_exit
from flowllm.server.sse import parse
from flowllm.selftest import _GGUF

AUTH = {"Authorization": "Bearer secret"}


@pytest.fixture
def tree(tmp_path):
    chats = tmp_path / "chats"
    reports = tmp_path / "reports"
    models = tmp_path / "models"
    chats.mkdir()
    reports.mkdir()
    models.mkdir()
    return chats, reports, models


@pytest.fixture
def client(tree):
    chats, reports, models = tree
    app = create_app(
        token="secret",
        fake_engine=True,
        chats_dir=chats,
        report_dirs=[reports],
        model_dirs=[str(models)],
    )
    with TestClient(app) as http:
        yield http


def test_import_flowllm_does_not_load_the_app_server():
    script = "import flowllm, sys; raise SystemExit(0 if 'starlette' not in sys.modules and 'uvicorn' not in sys.modules else 1)"
    result = subprocess.run([sys.executable, "-c", script], check=False)
    assert result.returncode == 0


def test_health_requires_the_bearer_token(client):
    assert client.get("/v1/health").status_code == 401
    assert client.get("/v1/health", headers={"Authorization": "Bearer no"}).status_code == 401
    ok = client.get("/v1/health", headers=AUTH)
    assert ok.status_code == 200
    body = ok.json()
    assert body["ok"] is True
    assert isinstance(body["version"], str) and body["version"]


def test_tokens_of_different_lengths_do_not_match():
    from flowllm.server.auth import tokens_match

    assert tokens_match("secret", "secret")
    assert not tokens_match("secret", "secretly")
    assert not tokens_match("", "secret")


def test_system_reports_backends_and_does_not_invent_a_speed(client):
    body = client.get("/v1/system", headers=AUTH).json()
    assert isinstance(body["memory_total_bytes"], int) and body["memory_total_bytes"] > 0
    assert isinstance(body["memory_free_bytes"], int)
    assert isinstance(body["disk_free_bytes"], int)
    assert "tok" not in json.dumps(body)
    ids = [item["id"] for item in body["backends"]]
    assert ids == ["native", "mlx", "llama.cpp"]
    for item in body["backends"]:
        if not item["available"]:
            assert isinstance(item["reason"], str) and item["reason"]


def test_registry_sizes_are_the_selftest_strings(client):
    registry = {item["id"]: item for item in client.get("/v1/models", headers=AUTH).json()["registry"]}
    for _label, (repo, filename, size) in _GGUF.items():
        entry = registry[f"{repo}/{filename}"]
        assert entry["download_size"] == size
        assert "download_bytes" not in entry


def test_fake_chat_is_deterministic_and_labels_its_stats(client):
    response = client.post(
        "/v1/chat",
        headers=AUTH,
        json={"model": "anywhere", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
    )
    assert response.status_code == 200
    events = parse(response.text)
    tokens = "".join(event["text"] for event in events if event["type"] == "token")
    assert tokens == "fake: hi"
    assert events[-1]["type"] == "done"
    stats = next(event for event in events if event["type"] == "stats")
    assert stats["fake"] is True
    assert stats["tok_per_s"] is None
    assert stats["backend"] == "fake"
    assert stats["layers_resident"] == 0
    assert all(line.startswith("data: ") for line in response.text.splitlines() if line and not line.startswith(":"))


def test_chat_cancel_stops_the_fake_stream(client):
    client.app.state.token_gate.clear()
    seen = threading.Event()
    box: dict = {}

    def consume():
        with client.stream(
            "POST",
            "/v1/chat",
            headers=AUTH,
            json={"model": "anywhere", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 20},
        ) as response:
            chunks = []
            for line in response.iter_lines():
                chunks.append(line)
                if "chat_id" in line and "id" not in box:
                    event = json.loads(line[len("data: ") :])
                    box["id"] = event["chat_id"]
                    seen.set()
            box["chunks"] = chunks

    thread = threading.Thread(target=consume)
    thread.start()
    try:
        assert seen.wait(5)
        cancelled = client.post("/v1/chat/cancel", headers=AUTH, json={"chat_id": box["id"]})
        assert cancelled.status_code == 200
    finally:
        client.app.state.token_gate.set()
        thread.join(5)
    assert not thread.is_alive()
    events = parse("\n".join(box["chunks"]) + "\n")
    assert events[-1]["type"] == "error"
    assert events[-1]["message"] == "cancelled"


def test_cancel_unknown_chat_is_404(client):
    assert client.post("/v1/chat/cancel", headers=AUTH, json={"chat_id": "missing"}).status_code == 404


def test_chat_round_trip(client, tree):
    created = client.post("/v1/chats", headers=AUTH, json={"model": "mlx:org/name", "messages": [{"role": "user", "content": "Hello there"}]}).json()
    assert created["title"] == "Hello there"
    assert created["model"] == "mlx:org/name"
    chat_id = created["id"]
    path = tree[0] / f"{chat_id}.json"
    assert path.is_file()
    listed = client.get("/v1/chats", headers=AUTH).json()["chats"]
    assert listed[0]["id"] == chat_id
    patched = client.patch(
        f"/v1/chats/{chat_id}",
        headers=AUTH,
        json={"messages": [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "yes"}]},
    ).json()
    assert patched["messages"][1]["content"] == "yes"
    assert patched["created"] == created["created"]
    assert client.get(f"/v1/chats/{chat_id}", headers=AUTH).json()["messages"][1]["content"] == "yes"
    assert client.delete(f"/v1/chats/{chat_id}", headers=AUTH).status_code == 200
    assert client.get(f"/v1/chats/{chat_id}", headers=AUTH).status_code == 404
    assert not path.is_file()


def test_reports_return_stored_numbers_unchanged(client, tree):
    folder = tree[1] / "mac-20261112-010203"
    folder.mkdir()
    stored = {
        "started": "2026-11-12T01:02:03+00:00",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "steps": [{"name": "bench 0.5b-fp16", "bench": {"tokens_per_second": 0.177, "tokens_per_second_std": 0.01}}],
    }
    (folder / "results.json").write_text(json.dumps(stored), encoding="utf-8")
    body = client.get("/v1/reports", headers=AUTH).json()["reports"]
    assert len(body) == 1
    assert body[0]["date"] == stored["started"]
    assert body[0]["model"] == stored["model"]
    assert body[0]["numbers"]["steps"][0]["bench"]["tokens_per_second"] == 0.177
    assert body[0]["numbers"]["steps"][0]["bench"]["tokens_per_second_std"] == 0.01


def test_parent_exit_conditions():
    assert should_exit(parent_pid=5, current_ppid=1, stdin_closed=False)
    assert should_exit(parent_pid=5, current_ppid=5, stdin_closed=True)
    assert not should_exit(parent_pid=5, current_ppid=5, stdin_closed=False)


def test_serve_prints_the_bound_port_and_exits_when_stdin_closes():
    import urllib.request

    proc = subprocess.Popen(
        [sys.executable, "-m", "flowllm", "serve", "--no-banner", "--port", "0", "--token", "secret", "--fake-engine"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        line = proc.stdout.readline()
        payload = json.loads(line)
        assert isinstance(payload["port"], int) and payload["port"] > 0
        assert payload["version"]
        request = urllib.request.Request(
            f"http://127.0.0.1:{payload['port']}/v1/health",
            headers={"Authorization": "Bearer secret"},
        )
        body = None
        last_error = None
        for _ in range(50):
            try:
                with urllib.request.urlopen(request, timeout=1) as response:
                    body = json.loads(response.read().decode())
                break
            except Exception as exc:
                last_error = exc
                time.sleep(0.05)
        assert body is not None, last_error
        assert body["ok"] is True
        if proc.stdin is not None:
            proc.stdin.close()
            proc.stdin = None
        proc.wait(timeout=5)
        assert proc.stdout.read() == ""
    finally:
        if proc.poll() is None:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.kill()
            proc.wait(timeout=5)
    assert proc.returncode == 0


def test_serve_rejects_a_public_host():
    import argparse

    from flowllm.cli import cmd_serve

    args = argparse.Namespace(host="0.0.0.0", port=0, token="t", fake_engine=True, debug=False)
    assert cmd_serve(args) == 2


def test_serve_command_parses():
    from flowllm.cli import build_parser

    args = build_parser().parse_args(["serve", "--token", "t", "--port", "9", "--fake-engine", "--no-banner"])
    assert args.command == "serve"
    assert args.port == 9
    assert args.fake_engine is True
    assert args.func.__name__ == "cmd_serve"


def test_fake_selftest_does_not_start_a_real_run(client):
    response = client.post("/v1/selftest", headers=AUTH, json={"mode": "decode"})
    assert response.status_code == 202
    events = _events(client, response.json()["id"])
    result = next(event for event in events if event["type"] == "result")
    assert result["fake"] is True
    assert "tokens_per_second" not in result
    assert events[-1]["type"] == "done"


def _events(client, job_id: str, timeout: float = 5) -> list[dict]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/v1/jobs/{job_id}/events", headers=AUTH)
        events = parse(response.text)
        if events and events[-1]["type"] in {"done", "error"}:
            return events
        time.sleep(0.02)
    raise AssertionError("job did not finish")
