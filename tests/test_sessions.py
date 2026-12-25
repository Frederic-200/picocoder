"""Saved conversations: saved after each turn, listed and continued with /resume, --resume and --continue."""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import pytest
from rich.console import Console

import picocoder.main as main_mod
from picocoder.config import Config, parse_cli
from picocoder.llm import ChatResult
from picocoder.main import App, repl_step
from picocoder.sessions import SESSIONS_KEEP, SessionStore, read_session


class Script:
    """Scripted model replies instead of a live Ollama."""

    def __init__(self, results: list[ChatResult]):
        self.results = list(results)
        self.seen: list[list[dict]] = []
        self.think_supported = None

    def chat(self, messages, tools, think, on_event=None):
        self.seen.append([dict(m) for m in messages])
        return self.results.pop(0)

    def list_models(self):
        return ["qwen3.5:4b"]

    def processor(self, model):
        return ""


def reply(text: str) -> ChatResult:
    return ChatResult(content=text)


def make_app(tmp_path: Path, results: list[ChatResult], answers: list[str] | None = None, **cfg_values):
    out = io.StringIO()
    queue = list(answers or [])
    cfg = Config(workspace_root=tmp_path.resolve(), **cfg_values)
    app = App(cfg, Script(results), Console(file=out, width=200), ask=lambda q: queue.pop(0) if queue else "")
    return app, out


def session_files(tmp_path: Path) -> list[Path]:
    folder = tmp_path / ".picocoder" / "sessions"
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def send(app: App, line: str) -> bool:
    return repl_step(app, lambda prompt: line)


def write_session(tmp_path: Path, name: str, messages: list[dict], updated: float, title: str = "", model: str = "qwen3.5:4b",
                  pinned: str = "") -> Path:
    folder = tmp_path / ".picocoder" / "sessions"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    data = {"version": 1, "started": name, "updated": updated, "title": title or messages[0]["content"],
            "model": model, "pinned": pinned, "messages": messages}
    path.write_text(json.dumps(data), encoding="utf-8")
    os.utime(path, (updated, updated))
    return path


def chat(text: str, answer: str) -> list[dict]:
    return [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]


# -- saving -------------------------------------------------------------------------------
def test_a_turn_is_saved_without_the_system_prompt(tmp_path: Path):
    app, _ = make_app(tmp_path, [reply("Hello Kite.")])
    send(app, "my project is called Kite")
    files = session_files(tmp_path)
    assert len(files) == 1
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["title"] == "my project is called Kite"
    assert [m["role"] for m in data["messages"]] == ["user", "assistant"]
    assert data["messages"][1]["content"] == "Hello Kite."
    assert data["model"] == app.config.model_name


def test_the_title_is_cut_to_one_short_line(tmp_path: Path):
    app, _ = make_app(tmp_path, [reply("ok")])
    send(app, "Current Status\n\nI've been working on a simple web gallery application with Angular frontend and AWS backend.")
    title = json.loads(session_files(tmp_path)[0].read_text(encoding="utf-8"))["title"]
    assert "\n" not in title and title.startswith("Current Status I've been") and title.endswith("…") and len(title) <= 61


def test_an_empty_chat_makes_no_file(tmp_path: Path):
    app, _ = make_app(tmp_path, [])
    send(app, "/context")
    send(app, "")
    assert session_files(tmp_path) == []


def test_an_unchanged_chat_is_not_written_again(tmp_path: Path):
    app, _ = make_app(tmp_path, [reply("ok")])
    send(app, "hello")
    path = session_files(tmp_path)[0]
    os.utime(path, (1_000_000, 1_000_000))
    send(app, "/context")
    assert path.stat().st_mtime == 1_000_000


def test_the_pinned_outline_is_saved(tmp_path: Path):
    app, _ = make_app(tmp_path, [reply("ok")])
    app.pinned = "src/\n  app.ts"
    send(app, "hello")
    assert json.loads(session_files(tmp_path)[0].read_text(encoding="utf-8"))["pinned"] == "src/\n  app.ts"


def test_a_stopped_turn_is_saved_with_every_tool_call_answered(tmp_path: Path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    calls = ChatResult(tool_calls=[
        {"function": {"name": "read_file", "arguments": {"path": "a.txt"}}},
        {"function": {"name": "read_file", "arguments": {"path": "a.txt"}}},
    ])
    app, _ = make_app(tmp_path, [calls])
    real = app.execute_call

    def stop_on_second(call, _seen=[]):
        _seen.append(call)
        if len(_seen) == 2:
            raise KeyboardInterrupt
        return real(call)

    app.execute_call = stop_on_second
    send(app, "read a.txt twice")
    messages = json.loads(session_files(tmp_path)[0].read_text(encoding="utf-8"))["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool"]
    assert messages[-1]["content"] == "[cancelled by user]"


def test_clear_starts_a_new_file_and_keeps_the_old(tmp_path: Path):
    app, _ = make_app(tmp_path, [reply("one"), reply("two")])
    send(app, "first chat")
    send(app, "/clear")
    send(app, "second chat")
    titles = sorted(json.loads(p.read_text(encoding="utf-8"))["title"] for p in session_files(tmp_path))
    assert titles == ["first chat", "second chat"]


def test_an_unwritable_folder_warns_once_and_the_chat_goes_on(tmp_path: Path):
    blocker = tmp_path / ".picocoder"
    blocker.write_text("not a folder", encoding="utf-8")
    app, out = make_app(tmp_path, [reply("one"), reply("two")])
    send(app, "first")
    send(app, "second")
    assert out.getvalue().count("Could not save this session") == 1
    assert app.messages[-1]["content"] == "two"


def test_only_the_newest_sessions_are_kept_never_the_one_in_use(tmp_path: Path):
    now = time.time()
    for n in range(SESSIONS_KEEP + 2):
        write_session(tmp_path, f"2026010{n:02d}-000000", chat(f"old {n}", "a"), updated=now - 10_000 + n)
    store = SessionStore(tmp_path / ".picocoder")
    assert store.save(chat("new one", "b"), "m", "") == ""
    left = session_files(tmp_path)
    assert len(left) == SESSIONS_KEEP and store.path in left
    titles = {json.loads(p.read_text(encoding="utf-8"))["title"] for p in left}
    assert "old 0" not in titles and "old 1" not in titles and "old 2" not in titles and "new one" in titles


def test_two_stores_started_at_once_get_different_files(tmp_path: Path):
    first = SessionStore(tmp_path / ".picocoder")
    first.save(chat("a", "b"), "m", "")
    second = SessionStore(tmp_path / ".picocoder")
    assert second.path != first.path


# -- reading ------------------------------------------------------------------------------
@pytest.mark.parametrize("content", [
    "{not json",
    json.dumps({"messages": "text"}),
    json.dumps({"messages": []}),
    json.dumps({"messages": [{"role": "system", "content": "x"}]}),
    json.dumps({"messages": [{"role": "user", "content": 5}]}),
    json.dumps({"messages": [{"role": "assistant", "content": "", "tool_calls": "x"}]}),
    json.dumps(["a"]),
])
def test_damaged_or_strange_files_are_never_loaded(tmp_path: Path, content: str):
    path = tmp_path / "x.json"
    path.write_text(content, encoding="utf-8")
    assert read_session(path) is None


# -- /resume ------------------------------------------------------------------------------
def test_resume_loads_the_picked_chat_with_a_fresh_system_prompt(tmp_path: Path):
    now = time.time()
    write_session(tmp_path, "20261219-090000", chat("older chat", "x"), updated=now - 500)
    write_session(tmp_path, "20261220-140000", chat("my project is Kite", "noted"), updated=now - 100, pinned="pin")
    app, out = make_app(tmp_path, [reply("It is Kite.")], answers=["1"])
    send(app, "/resume")
    text = out.getvalue()
    assert "copies of everything the model read" in text
    assert text.index("my project is Kite") < text.index("older chat")  # newest first
    assert "Resumed" in text and "2 messages" in text
    assert app.messages[0]["role"] == "system" and app.messages[1]["content"] == "my project is Kite"
    assert app.pinned == "pin"
    send(app, "what is my project called?")
    seen = app.client.seen[-1]
    assert seen[1]["content"] == "my project is Kite" and seen[0]["role"] == "system"


def test_a_resumed_chat_saves_to_a_new_file_and_the_old_stays(tmp_path: Path):
    old = write_session(tmp_path, "20261220-140000", chat("my project is Kite", "noted"), updated=time.time() - 100)
    before = old.read_text(encoding="utf-8")
    app, _ = make_app(tmp_path, [reply("Kite.")], answers=["1"])
    send(app, "/resume")
    assert len(session_files(tmp_path)) == 1  # nothing new until the chat changes
    send(app, "name?")
    files = session_files(tmp_path)
    assert len(files) == 2 and old.read_text(encoding="utf-8") == before
    new = next(p for p in files if p != old)
    data = json.loads(new.read_text(encoding="utf-8"))
    assert data["title"] == "my project is Kite (resumed)" and len(data["messages"]) == 4


def test_resume_enter_cancels(tmp_path: Path):
    write_session(tmp_path, "20261220-140000", chat("keep", "x"), updated=time.time())
    app, out = make_app(tmp_path, [], answers=[""])
    send(app, "/resume")
    assert "Nothing resumed." in out.getvalue() and len(app.messages) == 1


def test_resume_with_nothing_saved(tmp_path: Path):
    app, out = make_app(tmp_path, [])
    send(app, "/resume")
    assert "No saved sessions in this project." in out.getvalue()


def test_resume_skips_damaged_files_and_says_so(tmp_path: Path):
    write_session(tmp_path, "20261220-140000", chat("good", "x"), updated=time.time())
    (tmp_path / ".picocoder" / "sessions" / "bad.json").write_text("{oops", encoding="utf-8")
    app, out = make_app(tmp_path, [], answers=["1"])
    send(app, "/resume")
    assert "Skipped 1 damaged session file" in out.getvalue() and app.messages[1]["content"] == "good"


def test_resume_does_not_list_the_chat_in_use(tmp_path: Path):
    app, out = make_app(tmp_path, [reply("ok")])
    send(app, "current chat")
    send(app, "/resume")
    assert "No saved sessions in this project." in out.getvalue()


def test_an_oversize_chat_gets_a_note(tmp_path: Path):
    big = chat("x " * 20_000, "y")
    write_session(tmp_path, "20261220-140000", big, updated=time.time(), title="big")
    app, out = make_app(tmp_path, [], answers=["1"], num_ctx=4096)
    send(app, "/resume")
    assert "bigger than your context" in out.getvalue()


def test_another_model_is_mentioned(tmp_path: Path):
    write_session(tmp_path, "20261220-140000", chat("hi", "x"), updated=time.time(), model="qwen2.5-coder:3b")
    app, out = make_app(tmp_path, [], answers=["1"])
    send(app, "/resume")
    assert "That chat used qwen2.5-coder:3b" in out.getvalue()


def test_resume_is_in_help():
    assert any(name == "/resume" for name, _ in main_mod.HELP_ROWS)


# -- command line -------------------------------------------------------------------------
def test_cli_flags():
    assert parse_cli(["--continue"]).continue_session and not parse_cli([]).continue_session
    assert parse_cli(["--resume"]).resume


class FakeClient:
    def __init__(self, config):
        self.script = Script([reply("Kite.")])

    def check_health(self):
        return type("H", (), {"reachable": True, "model_available": True, "message": ""})()

    def close(self):
        pass

    def __getattr__(self, name):
        return getattr(self.script, name)


def run_main(monkeypatch, tmp_path: Path, argv: list[str], tty: bool) -> tuple[int, str]:
    out = io.StringIO()
    monkeypatch.setattr(main_mod, "OllamaClient", FakeClient)
    monkeypatch.setattr(main_mod, "Console", lambda: Console(file=out, width=200))
    monkeypatch.setattr(main_mod, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(main_mod, "repl", lambda app: 0)
    monkeypatch.chdir(tmp_path)

    class Stdin:
        def isatty(self):
            return tty

        def read(self):
            return ""

    monkeypatch.setattr(main_mod.sys, "stdin", Stdin())
    monkeypatch.setattr(main_mod, "reattach_console_stdin", lambda: None)
    code = main_mod.main(argv)
    return code, out.getvalue()


def test_continue_with_a_task_carries_on_from_the_newest(monkeypatch, tmp_path: Path):
    now = time.time()
    write_session(tmp_path, "20261219-090000", chat("older", "x"), updated=now - 500)
    write_session(tmp_path, "20261220-140000", chat("my project is Kite", "noted"), updated=now - 100)
    code, text = run_main(monkeypatch, tmp_path, ["--continue", "what is my project called?"], tty=True)
    assert code == 0 and "Resumed" in text
    files = session_files(tmp_path)
    assert len(files) == 3
    newest = max(files, key=lambda p: p.stat().st_mtime)
    messages = json.loads(newest.read_text(encoding="utf-8"))["messages"]
    assert messages[0]["content"] == "my project is Kite" and messages[-1]["content"] == "Kite."


def test_continue_with_nothing_saved_starts_fresh(monkeypatch, tmp_path: Path):
    code, text = run_main(monkeypatch, tmp_path, ["--continue"], tty=True)
    assert code == 0 and "No saved sessions in this project; starting a new one." in text


def test_resume_without_a_terminal_points_to_continue(monkeypatch, tmp_path: Path):
    write_session(tmp_path, "20261220-140000", chat("x", "y"), updated=time.time())
    code, text = run_main(monkeypatch, tmp_path, ["--resume", "hi"], tty=False)
    assert "use --continue" in text
