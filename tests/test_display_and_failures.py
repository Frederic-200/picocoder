"""Labelled sections, timing, the live view, and requests that were cut off or timed out."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from picocoder.config import Config, load_config
from picocoder.context_manager import check_pairing, format_status
from picocoder.display import StreamView, TurnClock, live_view, seconds, section
from picocoder.llm import ChatResult, OllamaClient, OllamaError, OllamaTimeout, parse_tool_calls
from picocoder.main import App
from picocoder.safety import Safety
from tests.test_llm_parsing import FakeClient, _call, ndjson

CUT_OFF = '{"name": "create_file", "arguments": {"path": "agents.md", "content": "## Agents\n 1 Read the'


def make_app(root: Path, results, answers=None, **cfg):
    out = io.StringIO()
    replies = list(answers or [])
    fake = FakeClient(results)
    app = App(Config(workspace_root=root.resolve(), **cfg), fake, Console(file=out, width=110),
              ask=lambda q: replies.pop(0) if replies else "y")
    return app, fake, out


# -- cut-off requests -----------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    CUT_OFF, "```json\n" + CUT_OFF, "<tool_call>\n" + CUT_OFF,
    '<tool_call>{"name": "create_file", "arguments": {"path": "a", }}</tool_call>',
    '{"name": "edit_file", "arguments": {"path": "a", "search_block": "C:\\q"}}',
])
def test_broken_file_request_is_an_error_not_an_answer(text):
    calls, cleaned = parse_tool_calls([], text)
    assert len(calls) == 1 and calls[0].broken and "Nothing was written" in calls[0].error
    assert cleaned == "" and calls[0].arguments == {}


@pytest.mark.parametrize("text", [
    '{"name": "my-app", "version": ', '{"name": "read_file", "arguments": {}} is an example call', "Use { and }", "",
])
def test_ordinary_text_is_not_a_broken_request(text):
    calls, cleaned = parse_tool_calls([], text)
    assert calls == [] and cleaned == text.strip()


def test_broken_request_is_retried_once_and_kept_out_of_history(tmp_path: Path):
    app, fake, out = make_app(tmp_path, [
        ChatResult(content=CUT_OFF, truncated=True),
        ChatResult(tool_calls=[_call("create_file", path="agents.md", content="short")]),
        ChatResult(content="Done."),
    ])
    app.run_turn("make agents.md")
    assert (tmp_path / "agents.md").read_text(encoding="utf-8") == "short"
    assert "Read the" not in json.dumps(app.messages) and "Read the" not in out.getvalue()
    assert "Nothing was written" in json.dumps(fake.calls[1])
    assert "Files changed: agents.md" in out.getvalue() and check_pairing(app.messages)


def test_two_broken_requests_stop_the_turn(tmp_path: Path):
    app, fake, out = make_app(tmp_path, [ChatResult(content=CUT_OFF)] * 5)
    app.run_turn("make agents.md")
    assert len(fake.calls) == 2 and [p.name for p in tmp_path.iterdir()] == [".picocoder"]  # only the raw record
    assert not (tmp_path / "agents.md").exists()
    assert "broken request twice" in out.getvalue() and "No files changed" in out.getvalue()
    assert check_pairing(app.messages)


# -- timeouts -----------------------------------------------------------------------------------------

def test_timeout_before_any_text_is_retried_once():
    tries = []

    def handler(request):
        tries.append(1)
        if len(tries) == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, content=ndjson({"message": {"content": "ready"}}, {"done": True}))

    events = []
    client = OllamaClient(Config(), transport=httpx.MockTransport(handler))
    assert client.chat([], None, False, lambda k, t: events.append(k)).content == "ready"
    assert len(tries) == 2 and events[0] == "retry"


def test_timeout_mid_reply_is_not_retried():
    tries = []

    class Stalls(httpx.SyncByteStream):
        def __iter__(self):
            yield ndjson({"message": {"content": "par"}})
            raise httpx.ReadTimeout("slow")

    def handler(request):
        tries.append(1)
        return httpx.Response(200, stream=Stalls())

    with pytest.raises(OllamaTimeout) as caught:
        OllamaClient(Config(), transport=httpx.MockTransport(handler)).chat([], None, False)
    assert len(tries) == 1
    assert "sent nothing for 10 minutes" in str(caught.value) and "large file" in str(caught.value)
    assert "--ctx" not in str(caught.value)


def test_long_silence_is_allowed_while_a_tool_call_is_written():
    # Ollama holds back a tool call until it is complete; 120 s cut off a 900-token file at 7 tokens/s.
    from picocoder.llm import HTTP_TIMEOUT

    assert HTTP_TIMEOUT.read >= 600 and HTTP_TIMEOUT.connect <= 10


def test_failed_message_leaves_the_history(tmp_path: Path):
    app, fake, out = make_app(tmp_path, [])

    def fail(*args):
        raise OllamaError("Ollama timed out")

    fake.chat = fail
    app.run_turn("build it")
    assert [m["role"] for m in app.messages] == ["system"]
    assert "Ollama timed out" in out.getvalue() and "total" in out.getvalue()


# -- layout and timing -----------------------------------------------------------------------------------

def test_thinking_and_response_are_labelled_and_printed_once(tmp_path: Path):
    app, _, out = make_app(tmp_path, [ChatResult(content="UNIQUE answer", thinking="\n".join(f"idea {i}" for i in range(20)))])
    app.run_turn("say hello")
    text = out.getvalue()
    assert text.index("Thinking · qwen3.5:4b · last 12 of 20 lines") < text.index("Response · qwen3.5:4b")
    assert text.count("UNIQUE answer") == 1
    assert "answer began" in text and "No files changed" in text


def test_section_labels_are_centered():
    out = io.StringIO()
    section(Console(file=out, width=41), "You")
    line = out.getvalue().rstrip("\n")
    left, right = line.split(" You ")
    assert set(left + right) == {"─"} and abs(len(left) - len(right)) <= 1


def test_question_turn_does_not_mention_files(tmp_path: Path):
    app, _, out = make_app(tmp_path, [ChatResult(content="8123")])
    app.run_turn("What port is it?")
    assert "total" in out.getvalue() and "files changed" not in out.getvalue().lower()


def test_shell_use_is_reported(tmp_path: Path):
    app, _, out = make_app(tmp_path, [ChatResult(tool_calls=[_call("run_shell", command="x")]), ChatResult(content="ok")])
    app.tools._shell_runner = lambda cmd, timeout: (0, "fine")
    app.run_turn("run x")
    assert "No files changed · a shell command also ran" in out.getvalue()


def test_live_view_leaves_nothing_behind_after_a_long_reply():
    out = io.StringIO()
    console = Console(file=out, force_terminal=True, width=80, height=20, legacy_windows=False)
    view = StreamView(console)
    with live_view(view) as v:
        v.on_event("content", "\n\n".join(f"row-{i}" for i in range(200)))
    # Rich's last frame ignores the screen height, so before the fix it printed all 200 rows here.
    assert "row-0\x1b" not in out.getvalue() and "row-0 " not in out.getvalue() and "row-50" not in out.getvalue()


def test_live_view_shows_the_newest_lines_and_hides_raw_requests():
    console = Console(file=io.StringIO(), width=80, height=20, record=True)
    view = StreamView(console)
    view.on_event("content", "\n\n".join(f"row-{i}" for i in range(200)))
    console.print(view)
    text = console.export_text()
    assert "row-199" in text and "row-0\n" not in text and len(text.splitlines()) < 20
    view = StreamView(console)
    view.on_event("content", CUT_OFF)
    console.print(view)
    text = console.export_text()
    assert "preparing a tool request" in text and "Read the" not in text


def test_waiting_for_the_user_is_not_counted(tmp_path: Path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr("picocoder.display.time.monotonic", lambda: now[0])
    app, _, _ = make_app(tmp_path, [])

    def slow_answer(question):
        now[0] += 30
        return "y"

    app._ask = slow_answer
    app.begin_turn()
    now[0] += 5
    app.safety.ask("ok?")
    assert app.clock.elapsed() == pytest.approx(5)
    assert (seconds(12.44), seconds(125)) == ("12.4s", "2m 05s")


# -- CPU/GPU label and AGENTS.md -----------------------------------------------------------------------

@pytest.mark.parametrize("vram, label", [(0, "CPU"), (1000, "GPU"), (400, "CPU 60% / GPU 40%")])
def test_processor_label(vram, label):
    def handler(request):
        return httpx.Response(200, json={"models": [{"name": "qwen3:4b", "size": 1000, "size_vram": vram}]})

    client = OllamaClient(Config(), transport=httpx.MockTransport(handler))
    assert client.processor("qwen3:4b") == label and client.processor("other:1b") == ""
    assert f"qwen3.5:4b ({label})" in format_status(Config(), 1, label)


def test_processor_label_survives_a_dead_server():
    def handler(request):
        raise httpx.ConnectError("down")

    assert OllamaClient(Config(), transport=httpx.MockTransport(handler)).processor("x") == ""


def test_agents_md_is_loaded_in_any_letter_case(tmp_path: Path):
    (tmp_path / "agents.md").write_text("from agents", encoding="utf-8")
    cfg, _ = load_config(None, env={}, workspace_root=tmp_path)
    assert (cfg.rules_text, cfg.rules_source) == ("from agents", "agents.md")
    (tmp_path / ".picocoderrules").write_text("own rules", encoding="utf-8")
    assert load_config(None, env={}, workspace_root=tmp_path)[0].rules_text == "own rules"


# -- square brackets are text, not styling ------------------------------------------------------------------

def test_prompts_keep_their_square_brackets(tmp_path: Path, monkeypatch):
    out = io.StringIO()
    safety = Safety(Config(workspace_root=tmp_path.resolve()), Console(file=out, width=110))
    monkeypatch.setattr("builtins.input", lambda *args: "y")
    assert safety.approve_create(tmp_path / "a.md", "hi", None) and safety.approve_edit(tmp_path / "a.md", "a\n", "b\n")
    assert safety.approve_shell("dir")
    text = out.getvalue()
    assert "Write this file? [y]es / [n]o / [a]lways:" in text and "Apply this edit? [y]es / [n]o / [a]lways:" in text
    assert "Run this command? [y/N]:" in text


def test_help_and_file_names_keep_their_square_brackets(tmp_path: Path):
    (tmp_path / "[id].ts").write_text("x", encoding="utf-8")
    app, _, out = make_app(tmp_path, [ChatResult(tool_calls=[_call("read_file", path="[id].ts")]), ChatResult(content="ok")])
    app.run_turn("check it")
    app.handle_command("/help")
    app.handle_command("/context")
    assert '> read_file("[id].ts")' in out.getvalue() and "/map [path]" in out.getvalue()
    assert "Files read: [id].ts" in out.getvalue()
