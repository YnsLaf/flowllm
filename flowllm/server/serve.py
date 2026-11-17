"""Bind 127.0.0.1 and serve until the parent app exits.

stdout gets exactly one JSON line, ``{"port": ..., "version": ...}``, once
the socket is bound. Uvicorn logs go to stderr. ``--port 0`` asks the
kernel for a free port; the printed port is the one that was bound, not a
guess followed by a second bind.
"""

from __future__ import annotations

import inspect
import json
import socket
import sys


def run(*, port: int = 0, token: str, fake_engine: bool = False) -> int:
    import uvicorn

    from flowllm import __version__

    from .app import create_app
    from .parent import watch

    if port < 0 or port > 65535:
        raise ValueError(f"port {port} is out of range")
    app = create_app(token=token, fake_engine=fake_engine)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError as exc:
        sock.close()
        raise RuntimeError(f"could not bind 127.0.0.1:{port}: {exc}") from exc
    sock.set_inheritable(True)
    bound = int(sock.getsockname()[1])
    sys.stdout.write(json.dumps({"port": bound, "version": __version__}) + "\n")
    sys.stdout.flush()
    watch()
    config = uvicorn.Config(app, log_level="warning", access_log=False, lifespan="off")
    server = uvicorn.Server(config)
    run_with = getattr(server, "run", None)
    if run_with is not None and "sockets" in inspect.signature(run_with).parameters:
        server.run(sockets=[sock])
    else:
        import asyncio

        asyncio.run(server.serve(sockets=[sock]))
    return 0
