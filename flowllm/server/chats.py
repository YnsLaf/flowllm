"""Saved conversations as one JSON file each.

The macOS app reads ``~/Library/Application Support/FlowLLM/chats``.
The directory is created on the first write. Ids are restricted to a
short token so a request cannot escape the directory.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def default_dir() -> Path:
    override = os.environ.get("FLOWLLM_CHATS_DIR")
    if override:
        return Path(override)
    return Path.home() / "Library" / "Application Support" / "FlowLLM" / "chats"


class ChatStore:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else default_dir()

    def list(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        found = []
        for path in self.root.glob("*.json"):
            chat = _read(path)
            if chat is not None:
                found.append(chat)
        found.sort(key=lambda chat: chat.get("updated") or "", reverse=True)
        return found

    def get(self, chat_id: str) -> dict | None:
        path = self._path(chat_id)
        if path is None or not path.is_file():
            return None
        return _read(path)

    def create(self, payload: dict) -> dict:
        chat_id = uuid.uuid4().hex
        now = _now()
        messages = _messages(payload.get("messages") or [])
        chat = {
            "id": chat_id,
            "title": _title(payload.get("title"), messages),
            "model": _optional_str(payload.get("model")),
            "messages": messages,
            "created": now,
            "updated": now,
        }
        self._write(chat)
        return chat

    def update(self, chat_id: str, payload: dict) -> dict | None:
        chat = self.get(chat_id)
        if chat is None:
            return None
        if "title" in payload:
            chat["title"] = _title(payload.get("title"), chat["messages"])
        if "model" in payload:
            chat["model"] = _optional_str(payload.get("model"))
        if "messages" in payload:
            chat["messages"] = _messages(payload.get("messages") or [])
            if "title" not in payload and chat["title"] in {"", "New chat"}:
                chat["title"] = _title(None, chat["messages"])
        chat["updated"] = _now()
        self._write(chat)
        return chat

    def delete(self, chat_id: str) -> bool:
        path = self._path(chat_id)
        if path is None or not path.is_file():
            return False
        path.unlink()
        return True

    def _path(self, chat_id: str) -> Path | None:
        if not isinstance(chat_id, str) or not _ID.match(chat_id):
            return None
        return self.root / f"{chat_id}.json"

    def _write(self, chat: dict) -> None:
        path = self.root / f"{chat['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(chat, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)


def _read(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    if not isinstance(payload, dict) or not payload.get("id"):
        return None
    return payload


def _messages(value) -> list[dict]:
    if not isinstance(value, list):
        raise ValueError("messages must be a list")
    cleaned = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("each message must be an object")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError("each message needs a string role and content")
        cleaned.append({"role": role, "content": content})
    return cleaned


def _title(given, messages: list[dict]) -> str:
    if isinstance(given, str) and given.strip():
        return given.strip()[:80]
    for message in messages:
        if message.get("role") == "user" and message.get("content"):
            return str(message["content"]).strip()[:80] or "New chat"
    return "New chat"


def _optional_str(value) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("model must be a string")
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
