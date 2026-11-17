"""Starlette routes for the local API. The process entry point is ``serve``."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from . import runners
from .auth import authorized
from .catalog import list_models
from .chat_stream import iter_fake, iter_real, parse_chat_body
from .chats import ChatStore
from .engine_slot import EngineSlot
from .errors import HubError
from .hub import fake_resolve, parse_model_id, parse_quant, resolve_model, run_fake_download
from .jobs import Jobs
from .reports import list_reports
from .sse import frame
from .system_info import snapshot

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class BearerMiddleware:
    """Reject every ``/v1`` request whose bearer token does not match."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and str(scope.get("path") or "").startswith("/v1/"):
            token = scope["app"].state.token
            if not authorized(_header(scope, b"authorization"), token):
                body = b'{"error":"unauthorized"}'
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def create_app(
    *,
    token: str,
    fake_engine: bool = False,
    chats_dir: Path | None = None,
    model_dirs: list[str] | None = None,
    report_dirs: list[Path] | None = None,
    hub_override=None,
) -> Starlette:
    app = Starlette(routes=_routes(), exception_handlers={HTTPException: _http_error, Exception: _unhandled})
    app.state.token = token
    app.state.fake_engine = fake_engine
    app.state.chats = ChatStore(chats_dir)
    app.state.model_dirs = model_dirs
    app.state.report_dirs = report_dirs
    app.state.jobs = Jobs()
    app.state.slot = EngineSlot()
    app.state.hub_override = hub_override
    # Tests clear this so a chat blocks between tokens and cancel can be observed.
    # It stays set in production, so wait() returns immediately.
    gate = threading.Event()
    gate.set()
    app.state.token_gate = gate
    app.add_middleware(BearerMiddleware)
    return app


def _routes() -> list[Route]:
    return [
        Route("/v1/health", health, methods=["GET"]),
        Route("/v1/system", system, methods=["GET"]),
        Route("/v1/models", models, methods=["GET"]),
        Route("/v1/models/resolve", resolve, methods=["GET"]),
        Route("/v1/models/download", download, methods=["POST"]),
        Route("/v1/models/prepare", prepare, methods=["POST"]),
        Route("/v1/chat", chat, methods=["POST"]),
        Route("/v1/chat/cancel", cancel_chat, methods=["POST"]),
        Route("/v1/chats", chats_collection, methods=["GET", "POST"]),
        Route("/v1/chats/{chat_id}", chat_item, methods=["GET", "PATCH", "DELETE"]),
        Route("/v1/selftest", selftest, methods=["POST"]),
        Route("/v1/tune", tune, methods=["POST"]),
        Route("/v1/bench", bench, methods=["POST"]),
        Route("/v1/images", images, methods=["POST"]),
        Route("/v1/jobs/{job_id}/events", job_events, methods=["GET"]),
        Route("/v1/jobs/{job_id}/cancel", cancel_job, methods=["POST"]),
        Route("/v1/reports", reports, methods=["GET"]),
    ]


async def health(_request):
    from flowllm import __version__

    return JSONResponse({"ok": True, "version": __version__})


async def system(_request):
    return JSONResponse(snapshot())


async def models(request):
    return JSONResponse(list_models(request.app.state.model_dirs))


async def resolve(request):
    model_id = request.query_params.get("id")
    if not model_id:
        return _error("id is required", 400)
    try:
        return JSONResponse(_resolve(request.app, model_id))
    except HubError as exc:
        return _error(str(exc), exc.status)
    except ValueError as exc:
        return _error(str(exc), 400)


async def download(request):
    try:
        body = await _body(request)
    except ValueError as exc:
        return _error(str(exc), 400)
    model_id = body.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        return _error("id is required", 400)
    if body.get("confirmed") is not True:
        return JSONResponse(_refusal(model_id), status_code=400)
    try:
        quant = parse_quant(body.get("quant"))
    except ValueError as exc:
        return _error(str(exc), 400)
    prepare_after = body.get("prepare") is True
    if prepare_after:
        try:
            info = _resolve(request.app, model_id)
        except HubError as exc:
            return _error(str(exc), exc.status)
        except ValueError as exc:
            return _error(str(exc), 400)
        if not info.get("prepare_supported"):
            return JSONResponse({"error": info.get("prepare_reason"), "id": model_id}, status_code=400)
    job = _start_download(request.app, model_id.strip(), prepare_after, quant)
    return JSONResponse({"id": job.id, "kind": job.kind, "status": job.status}, status_code=202)


async def prepare(request):
    try:
        body = await _body(request)
        quant = parse_quant(body.get("quant"))
    except ValueError as exc:
        return _error(str(exc), 400)
    source = body.get("path") or body.get("id")
    if not isinstance(source, str) or not source.strip():
        return _error("id or path is required", 400)
    source = source.strip()
    # A repo id makes prepare_layers call snapshot_download. That is a
    # download, so it needs the same confirmation as /v1/models/download.
    if not Path(source).expanduser().is_dir() and body.get("confirmed") is not True:
        return JSONResponse(
            {
                "error": "preparing a repo id can download weights; send confirmed true, or download with prepare true after GET /v1/models/resolve",
                "id": source,
            },
            status_code=400,
        )
    job = _start_job(request.app, "prepare", lambda: runners.prepare_args(source, quant))
    return JSONResponse({"id": job.id, "kind": job.kind, "status": job.status}, status_code=202)


async def chat(request):
    try:
        fields = parse_chat_body(await _body(request))
    except ValueError as exc:
        return _error(str(exc), 400)
    slot = request.app.state.slot
    if not slot.start(fields["chat_id"]):
        return _error("a model is already in use", 409)
    cancel = slot.event(fields["chat_id"])
    gate = request.app.state.token_gate
    fake = request.app.state.fake_engine

    def frames():
        try:
            if fake:
                events = iter_fake(fields["messages"], fields["max_tokens"], fields["chat_id"], cancel, gate)
            else:
                events = iter_real(
                    slot,
                    fields["model"],
                    fields["messages"],
                    fields["max_tokens"],
                    fields["temperature"],
                    fields["top_p"],
                    fields["backend"],
                    fields["chat_id"],
                    cancel,
                    gate,
                )
            for event in events:
                yield frame(event)
        finally:
            slot.finish(fields["chat_id"])

    headers = {**SSE_HEADERS, "X-Chat-Id": fields["chat_id"]}
    return StreamingResponse(frames(), media_type="text/event-stream", headers=headers)


async def cancel_chat(request):
    try:
        body = await _body(request)
    except ValueError as exc:
        return _error(str(exc), 400)
    chat_id = body.get("chat_id")
    if not isinstance(chat_id, str) or not chat_id:
        return _error("chat_id is required", 400)
    if not request.app.state.slot.cancel(chat_id):
        return _error("no such chat", 404)
    return JSONResponse({"chat_id": chat_id, "status": "cancelled"})


async def chats_collection(request):
    store = request.app.state.chats
    if request.method == "GET":
        return JSONResponse({"chats": store.list()})
    try:
        body = await _body(request)
        chat = store.create(body)
    except ValueError as exc:
        return _error(str(exc), 400)
    return JSONResponse(chat, status_code=201)


async def chat_item(request):
    store = request.app.state.chats
    chat_id = request.path_params["chat_id"]
    if request.method == "GET":
        chat = store.get(chat_id)
        if chat is None:
            return _error("no such chat", 404)
        return JSONResponse(chat)
    if request.method == "DELETE":
        if not store.delete(chat_id):
            return _error("no such chat", 404)
        return JSONResponse({"ok": True, "id": chat_id})
    try:
        body = await _body(request)
    except ValueError as exc:
        return _error(str(exc), 400)
    try:
        chat = store.update(chat_id, body)
    except ValueError as exc:
        return _error(str(exc), 400)
    if chat is None:
        return _error("no such chat", 404)
    return JSONResponse(chat)


async def selftest(request):
    try:
        body = await _body(request)
    except ValueError as exc:
        return _error(str(exc), 400)
    mode = body.get("mode")
    if mode not in {"quick", "decode", "big"}:
        return _error("mode must be quick, decode, or big", 400)
    size = body.get("size") or "14b"
    if mode == "big" and size not in {"14b", "32b", "moe"}:
        return _error("size must be 14b, 32b, or moe", 400)
    job = _start_job(request.app, "selftest", lambda: runners.selftest_args(mode, size))
    return JSONResponse({"id": job.id, "kind": job.kind, "status": job.status, "may_download": True}, status_code=202)


async def tune(request):
    try:
        body = await _body(request)
    except ValueError as exc:
        return _error(str(exc), 400)
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        return _error("model is required", 400)
    job = _start_job(request.app, "tune", lambda: runners.tune_args(model.strip()))
    return JSONResponse({"id": job.id, "kind": job.kind, "status": job.status, "may_download": True}, status_code=202)


async def bench(request):
    try:
        body = await _body(request)
    except ValueError as exc:
        return _error(str(exc), 400)
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        return _error("model is required", 400)
    tokens = body.get("tokens")
    if tokens is not None and (isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1):
        return _error("tokens must be an integer >= 1", 400)
    job = _start_job(request.app, "bench", lambda: runners.bench_args(model.strip(), tokens))
    return JSONResponse({"id": job.id, "kind": job.kind, "status": job.status, "may_download": True}, status_code=202)


async def images(request):
    try:
        body = await _body(request)
        width, height = _size(body.get("size"))
    except ValueError as exc:
        return _error(str(exc), 400)
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return _error("prompt is required", 400)
    steps = body.get("steps", 20)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        return _error("steps must be an integer >= 1", 400)
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        return _error("model must be a string", 400)
    job = _start_job(
        request.app,
        "image",
        lambda: runners.image_args(prompt.strip(), steps, width, height, model),
    )
    return JSONResponse({"id": job.id, "kind": job.kind, "status": job.status}, status_code=202)


async def job_events(request):
    job = request.app.state.jobs.get(request.path_params["job_id"])
    if job is None:
        return _error("no such job", 404)
    return StreamingResponse(job.iter_sse(), media_type="text/event-stream", headers=SSE_HEADERS)


async def cancel_job(request):
    job = request.app.state.jobs.get(request.path_params["job_id"])
    if job is None:
        return _error("no such job", 404)
    job.cancel()
    return JSONResponse({"id": job.id, "status": "cancelled"})


async def reports(request):
    return JSONResponse({"reports": list_reports(request.app.state.report_dirs)})


def _resolve(app, model_id: str) -> dict:
    override = app.state.hub_override
    if override is not None:
        return override.resolve(model_id)
    if app.state.fake_engine:
        return fake_resolve(model_id)
    return resolve_model(model_id)


def _start_download(app, model_id: str, prepare_after: bool, quant: str | None):
    def run(job):
        override = app.state.hub_override
        if override is not None:
            return override.download(
                model_id,
                on_event=job.emit,
                cancel=job.cancel_event,
                prepare=prepare_after,
                quant=quant,
            )
        if app.state.fake_engine:
            return run_fake_download(model_id, on_event=job.emit, prepare=prepare_after, quant=quant)
        from .runners import spawn

        return spawn(job, runners.download_args(model_id, prepare_after, quant))

    return app.state.jobs.start("download", run)


def _start_job(app, kind: str, args_for):
    def run(job):
        if app.state.fake_engine:
            job.emit({"type": "log", "line": f"fake engine: {kind} not started", "fake": True})
            return {"fake": True, "kind": kind}
        from .runners import spawn

        return spawn(job, args_for())

    return app.state.jobs.start(kind, run)


def _refusal(model_id: str) -> dict:
    documented = None
    try:
        documented = parse_model_id(model_id).documented_size
    except ValueError:
        pass
    return {
        "error": "download refused until confirmed is true",
        "id": model_id,
        "documented_size": documented,
        "resolve": "/v1/models/resolve",
    }


def _size(value) -> tuple[int, int]:
    if value is None:
        return 1024, 1024
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value, value
    if isinstance(value, str) and "x" in value.lower():
        width, height = value.lower().split("x", 1)
        return int(width), int(height)
    if isinstance(value, dict) and "width" in value and "height" in value:
        return int(value["width"]), int(value["height"])
    raise ValueError("size must be a number, 'WxH', or {width, height}")


async def _body(request) -> dict:
    raw = await request.body()
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("body is not JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("body must be a JSON object")
    return payload


def _error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


async def _http_error(_request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, str) else "request failed"
    return JSONResponse({"error": detail}, status_code=exc.status_code)


async def _unhandled(_request, exc: Exception):
    return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


def _header(scope, name: bytes) -> str | None:
    for key, value in scope.get("headers") or []:
        if key.lower() == name:
            return value.decode("latin1")
    return None
