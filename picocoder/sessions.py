"""Saved conversations: one JSON file per session in the project's .picocoder/sessions/ folder."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SESSIONS_DIR = "sessions"
SESSIONS_KEEP = 10  # newest sessions kept per project; older ones are deleted after a save
SESSION_VERSION = 1
TITLE_CHARS = 60
ROLES = {"user", "assistant", "tool"}
RESUMED = " (resumed)"


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def make_title(messages: list[dict[str, Any]]) -> str:
    """The first words of the first user message, on one line."""
    for message in messages:
        if message.get("role") == "user":
            text = " ".join(str(message.get("content") or "").split())
            return text[:TITLE_CHARS] + ("…" if len(text) > TITLE_CHARS else "")
    return "(no message)"


def valid_messages(messages: Any) -> bool:
    """Only plain chat messages pico itself writes: a known role and text content."""
    if not isinstance(messages, list) or not messages:
        return False
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content", ""), str):
            return False
        calls = m.get("tool_calls")
        if calls is not None and not isinstance(calls, list):
            return False
    return True


@dataclass
class Saved:
    path: Path
    started: str
    updated: float
    title: str
    model: str
    pinned: str
    messages: list[dict[str, Any]] = field(default_factory=list)


def read_session(path: Path) -> Saved | None:
    """A saved session, or None when the file is damaged or holds messages pico does not understand."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not valid_messages(data.get("messages")):
        return None
    try:
        updated = float(data.get("updated") or path.stat().st_mtime)
    except (OSError, TypeError, ValueError):
        return None
    return Saved(
        path=path, started=str(data.get("started") or path.stem), updated=updated,
        title=str(data.get("title") or make_title(data["messages"])), model=str(data.get("model") or ""),
        pinned=str(data.get("pinned") or ""), messages=data["messages"],
    )


class SessionStore:
    """Saves the chat after each change and lists the sessions of one project."""

    def __init__(self, state_dir: Path):
        self.dir = state_dir / SESSIONS_DIR
        self.session_id = ""
        self.title_prefix = ""  # "" for a new session; the old title for a resumed one
        self.last_saved: str | None = None  # the JSON of the messages last written, to skip unchanged saves
        self.warned = False
        self.start_new()  # a free name, also when another pico started in the same second

    @property
    def path(self) -> Path:
        return self.dir / f"{self.session_id}.json"

    def start_new(self, title_prefix: str = "") -> None:
        """The next save goes to a new file; the old file stays as it is."""
        stamp = candidate = new_session_id()
        n = 2
        while (self.dir / f"{candidate}.json").exists():  # an unsaved name in use may be taken again
            candidate = f"{stamp}-{n}"
            n += 1
        self.session_id = candidate
        self.title_prefix = title_prefix
        self.last_saved = None

    def save(self, messages: list[dict[str, Any]], model: str, pinned: str) -> str:
        """Write the chat (without the system prompt) if it changed. Returns a warning, shown once, or ""."""
        chat = [m for m in messages if m.get("role") != "system"]
        if not any(m.get("role") == "user" for m in chat):
            return ""
        body = json.dumps(chat, ensure_ascii=False)
        if body == self.last_saved:
            return ""
        title = self.title_prefix or make_title(chat)
        if self.title_prefix and not title.endswith(RESUMED):
            title += RESUMED
        data = {
            "version": SESSION_VERSION, "started": self.session_id, "updated": time.time(),
            "title": title, "model": model, "pinned": pinned, "messages": chat,
        }
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            ignore = self.dir.parent / ".gitignore"
            if not ignore.exists():
                ignore.write_text("*\n", encoding="utf-8")
            temp = self.path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(temp, self.path)
        except OSError as exc:
            if self.warned:
                return ""
            self.warned = True
            return f"Could not save this session ({exc}); the chat goes on, but /resume will not find it."
        self.last_saved = body
        self.clean_up()
        return ""

    def clean_up(self) -> None:
        """Delete the sessions beyond the newest SESSIONS_KEEP, never the one in use."""
        files = sorted(self.dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[SESSIONS_KEEP:]:
            if old != self.path:
                try:
                    old.unlink()
                except OSError:
                    pass

    def list(self) -> tuple[list[Saved], int]:
        """Saved sessions, newest first, and how many files were skipped as damaged."""
        if not self.dir.is_dir():
            return [], 0
        found: list[Saved] = []
        skipped = 0
        for path in self.dir.glob("*.json"):
            saved = read_session(path)
            if saved is None:
                skipped += 1
            else:
                found.append(saved)
        found.sort(key=lambda s: s.updated, reverse=True)
        return found, skipped
