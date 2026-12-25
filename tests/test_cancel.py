"""Ctrl+C while a request runs: it stops at once, closes the connection, and the chat stays usable."""

from __future__ import annotations

import http.server
import io
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

import picocoder.cancel as cancel
from picocoder.config import Config
from picocoder.llm import ChatResult, OllamaClient, OllamaError
from picocoder.main import App, repl, repl_step
from tests.test_llm_parsing import FakeClient


@pytest.fixture
def silent_server():
    """Accepts requests and sends nothing, like Ollama while it reads a long prompt."""
    release, seen = threading.Event(), []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(self.path)
            release.wait(10)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    release.set()
    server.shutdown()


def test_waiting_request_stops_at_once_and_its_thread_ends(silent_server, monkeypatch):
    url, seen = silent_server
    helpers = []

    class Helper(threading.Thread):
        """Waiting for it is interrupted once the server has the request, like a real Ctrl+C."""

        def join(self, timeout=None):
            if not helpers and seen:
                helpers.append(self)
                raise KeyboardInterrupt
            super().join(timeout)

    client = OllamaClient(Config(ollama_base_url=url))
    monkeypatch.setattr(cancel, "threading", SimpleNamespace(Thread=Helper))
    old, start = client._http, time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        client.chat([{"role": "user", "content": "hi"}], None, False)
    assert time.monotonic() - start < 2 and old.is_closed and not client._http.is_closed
    helpers[0].join(3)
    assert not helpers[0].is_alive()


def test_results_and_errors_come_through():
    assert cancel.run_cancellable(lambda: 5, lambda: None) == 5
    with pytest.raises(OllamaError, match="Cannot reach"):
        OllamaClient(Config(ollama_base_url="http://127.0.0.1:9")).list_models()


def make_app(tmp_path: Path, client) -> tuple[App, io.StringIO]:
    out = io.StringIO()
    return App(Config(workspace_root=tmp_path), client, Console(file=out, width=100), ask=lambda q: "n"), out


def test_cancelled_question_does_not_come_back(tmp_path):
    client = FakeClient([])
    client.chat = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt())
    app, out = make_app(tmp_path, client)
    app.submit("What is this?")
    assert len(app.messages) == 1 and "turn cancelled" in out.getvalue()


def test_cancel_after_a_tool_keeps_the_exchange(tmp_path):
    replies = [ChatResult(tool_calls=[{"function": {"name": "list_files", "arguments": {}}}]), KeyboardInterrupt()]
    client = FakeClient([])

    def chat(*args):
        reply = replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    client.chat = chat
    app, _ = make_app(tmp_path, client)
    app.submit("look around")
    assert [m["role"] for m in app.messages] == ["system", "user", "assistant", "tool"]


def test_ctrl_c_at_the_status_line_does_not_close_picocoder(tmp_path, monkeypatch):
    app, out = make_app(tmp_path, FakeClient([]))
    states = [KeyboardInterrupt(), "ready"]

    def status():
        state = states.pop(0)
        if isinstance(state, BaseException):
            raise state
        return state

    app.status = status
    monkeypatch.setattr("picocoder.main.make_prompt_reader", lambda console: lambda prompt: "/exit")
    assert repl(app) == 0 and "ready" in out.getvalue() and "Bye." in out.getvalue()


def test_prompt_step(tmp_path):
    app, _ = make_app(tmp_path, FakeClient([ChatResult(content="Hello")]))

    def end(prompt):
        raise EOFError

    assert repl_step(app, lambda p: "  ") and repl_step(app, lambda p: "hi") and not repl_step(app, end)
    assert app.messages[-1]["content"] == "Hello"
