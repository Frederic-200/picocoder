"""Thinking stream parsing, the Ollama protocol (mocked transport), tool-call normalization and loop guard."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from picocoder.config import Config
from picocoder.llm import (
    ChatResult,
    LoopDetector,
    OllamaClient,
    OllamaError,
    ThinkStreamParser,
    normalize_args,
    parse_tool_calls,
    split_thinking,
)


def feed_all(chunks: list[str]) -> tuple[str, str]:
    p = ThinkStreamParser()
    segs = []
    for c in chunks:
        segs += p.feed(c)
    segs += p.flush()
    think = "".join(t for k, t in segs if k == "think")
    content = "".join(t for k, t in segs if k == "content")
    return think, content


# -- <think> parsing ------------------------------------------------------------------------

def test_think_tags_split_across_tiny_chunks():
    text = "<think>plan: read file</think>Here is the answer."
    chunks = [text[i:i + 2] for i in range(0, len(text), 2)]
    think, content = feed_all(chunks)
    assert think == "plan: read file"
    assert content == "Here is the answer."
    assert "<" not in content


def test_think_tags_char_by_char_with_prefix_content():
    text = "Intro <think>a<b</think> done"
    think, content = feed_all(list(text))
    assert think == "a<b"
    assert content == "Intro  done"


def test_bare_closing_think_tag():
    # Whole text: reasoning before a bare </think> is classified as thinking.
    assert split_thinking("reasoning here</think>\n\nFinal") == ("reasoning here", "\n\nFinal")
    # Streamed: the tag split across chunks never leaks into content.
    _, content = feed_all(["reasoning here", "</th", "ink>\n\nFinal"])
    assert "</th" not in content and "ink>" not in content


def test_bare_closing_think_tag_final_result_is_reclassified():
    def handler(request):
        return httpx.Response(200, content=ndjson(
            {"message": {"content": "reasoning here"}},
            {"message": {"content": "</th"}},
            {"message": {"content": "ink>\n\nFinal"}},
            {"done": True},
        ))

    result = make_client(handler).chat([], None, False)
    assert result.thinking == "reasoning here" and result.content == "Final"


def test_plain_content_with_angle_brackets_untouched():
    think, content = feed_all(["if a < b and b > c: <tag>", " x"])
    assert think == ""
    assert content == "if a < b and b > c: <tag> x"


def test_split_thinking_helper():
    assert split_thinking("<think>x</think>y") == ("x", "y")


# -- Ollama protocol via httpx.MockTransport -------------------------------------------------------

def ndjson(*chunks: dict) -> bytes:
    return ("\n".join(json.dumps(c) for c in chunks) + "\n").encode()


def make_client(handler) -> OllamaClient:
    return OllamaClient(Config(workspace_root=Path(".").resolve()), transport=httpx.MockTransport(handler))


def test_message_thinking_field_and_payload():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, content=ndjson(
            {"message": {"role": "assistant", "thinking": "Let me ", "content": ""}},
            {"message": {"role": "assistant", "thinking": "think.", "content": ""}},
            {"message": {"role": "assistant", "content": "Done."}},
            {"done": True, "prompt_eval_count": 120, "eval_count": 7},
        ))

    events = []
    result = make_client(handler).chat([{"role": "user", "content": "hi"}], None, True, lambda k, t: events.append((k, t)))
    assert result.thinking == "Let me think."
    assert result.content == "Done."
    assert result.prompt_tokens == 120
    p = seen["payload"]
    assert p["think"] is True and p["stream"] is True and p["keep_alive"] == "10m"
    assert p["options"] == {"num_ctx": 4096, "temperature": 0.2, "num_predict": 2048}
    assert ("think", "Let me ") in events


def test_inband_think_tags_in_content_stream():
    def handler(request):
        return httpx.Response(200, content=ndjson(
            {"message": {"content": "<thi"}},
            {"message": {"content": "nk>hmm</thi"}},
            {"message": {"content": "nk>Answer"}},
            {"done": True},
        ))

    result = make_client(handler).chat([], None, False)
    assert result.thinking == "hmm" and result.content == "Answer"


def test_http_400_on_think_retries_without_field():
    payloads = []

    def handler(request):
        body = json.loads(request.content)
        payloads.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "invalid field: think"})
        return httpx.Response(200, content=ndjson({"message": {"content": "ok"}}, {"done": True}))

    client = make_client(handler)
    result = client.chat([], None, False)
    assert result.content == "ok"
    assert "think" in payloads[0] and "think" not in payloads[1]
    assert client.think_supported is False
    client.chat([], None, False)
    assert "think" not in payloads[2]  # remembered: no more failed first attempt


def test_native_tool_calls_collected():
    def handler(request):
        return httpx.Response(200, content=ndjson(
            {"message": {"content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.py"}}}]}},
            {"done": True},
        ))

    result = make_client(handler).chat([], [], False)
    calls, _ = parse_tool_calls(result.tool_calls, result.content)
    assert calls[0].name == "read_file" and calls[0].arguments == {"path": "a.py"}


def test_ollama_errors_are_clean():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    client = make_client(refuse)
    with pytest.raises(OllamaError, match="Cannot reach Ollama"):
        client.chat([], None, False)
    health = client.check_health()
    assert not health.reachable and "Cannot reach Ollama" in health.message

    def not_found(request):
        return httpx.Response(404, json={"error": "model 'qwen3:4b' not found"})

    with pytest.raises(OllamaError, match="not found"):
        make_client(not_found).chat([], None, False)


def test_health_reports_missing_model_with_pull_command():
    def tags(request):
        return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})

    health = make_client(tags).check_health()
    assert health.reachable and not health.model_available
    assert "ollama pull qwen3.5:4b" in health.message
    assert make_client(tags).check_health("qwen3:4b").ok


# -- tool-call normalizer -------------------------------------------------------------------------

def test_native_tool_calls_with_string_arguments_and_aliases():
    native = [{"function": {"name": "read_file", "arguments": json.dumps({"file_path": "x.py", "start_line": "25", "end_line": "40"})}}]
    calls, content = parse_tool_calls(native, "  ")
    assert calls[0].arguments == {"path": "x.py", "start_line": 25, "end_line": 40}
    assert content == ""


def test_qwen_xml_tool_call_fallback():
    content = (
        "I'll edit it.\n<tool_call>\n"
        '{"name": "edit_file", "arguments": {"filepath": "a.py", "old_str": "x = 1", "new_str": "x = 2"}}\n'
        "</tool_call>"
    )
    calls, cleaned = parse_tool_calls([], content)
    assert len(calls) == 1
    assert calls[0].name == "edit_file"
    assert calls[0].arguments == {"path": "a.py", "search_block": "x = 1", "replace_block": "x = 2"}
    assert cleaned == "I'll edit it."


def test_multiple_and_unclosed_xml_calls():
    two = '<tool_call>{"name":"list_files","arguments":{}}</tool_call><tool_call>{"name":"repo_outline","arguments":{}}</tool_call>'
    calls, _ = parse_tool_calls(None, two)
    assert [c.name for c in calls] == ["list_files", "repo_outline"]
    calls, _ = parse_tool_calls(None, '<tool_call>{"name":"run_shell","arguments":{"cmd":"dir"}}')
    assert calls[0].arguments == {"command": "dir"}


def test_malformed_xml_call_reports_error():
    calls, _ = parse_tool_calls(None, "<tool_call>{not json</tool_call>")
    assert calls[0].error and "JSON" in calls[0].error


def test_markdown_json_fallback_only_when_whole_reply_is_a_call():
    fenced = '```json\n{"name": "search_code", "arguments": {"pattern": "TODO", "dir": "src"}}\n```'
    calls, cleaned = parse_tool_calls([], fenced)
    assert calls[0].name == "search_code"
    assert calls[0].arguments == {"query": "TODO", "path": "src"}
    assert cleaned == ""
    prose = 'Here is config:\n```json\n{"name": "read_file", "arguments": {}}\n```'
    calls, _ = parse_tool_calls([], prose)
    assert calls == []
    calls, _ = parse_tool_calls([], '```json\n{"name": "not_a_tool", "arguments": {}}\n```')
    assert calls == []


def test_several_json_calls_run_only_the_first():
    """Real qwen2.5-coder:3b output: later calls are guesses made before seeing any result."""
    lines = (
        '{"name": "read_file", "arguments": {"path": "calc.py"}}\n'
        '{"name": "edit_file", "arguments": {"path": "calc.py", "search_block": "a", "replace_block": "b"}}\n'
        '{"name": "run_shell", "arguments": {"command": "git add calc.py"}}'
    )
    for text in (lines, f"```json\n{lines}\n```", lines + '\n{"name": "run_sh'):
        calls, cleaned = parse_tool_calls([], text)
        assert [c.name for c in calls] == ["read_file"] and cleaned == ""
    calls, _ = parse_tool_calls([], '{"name": "read_file", "arguments": {}} is an example call')
    assert calls == []


def test_app_stops_runaway_reply(tmp_path: Path):
    from picocoder.main import App

    fake = FakeClient([ChatResult(content="loop " * 5000, truncated=True)])
    out = io.StringIO()
    app = App(Config(workspace_root=tmp_path.resolve()), fake, Console(file=out), ask=lambda q: "y")
    app.run_turn("hi")
    assert "started repeating itself" in out.getvalue() and len(fake.calls) == 1
    assert len(app.messages[-1]["content"]) <= 1500


def test_length_cap_is_reported():
    def handler(request):
        return httpx.Response(200, content=ndjson({"message": {"content": "x"}}, {"done": True, "done_reason": "length"}))

    assert make_client(handler).chat([], None, False).truncated is True


def test_alias_normalization_details():
    assert normalize_args("list_files", {"dir": "src", "max_depth": "2"}) == {"directory": "src", "max_depth": 2}
    assert normalize_args("list_files", {"path": "src"}) == {"directory": "src"}
    assert normalize_args("run_shell", {"powershell": "Get-Date"}) == {"command": "Get-Date"}
    assert normalize_args("search_code", {"regex": "a+", "directory": "x"}) == {"query": "a+", "path": "x"}
    assert normalize_args("edit_file", {"target_file": "f", "search": "a", "replacement": "b"}) == {
        "path": "f", "search_block": "a", "replace_block": "b"}
    # canonical key wins over alias; unknown keys dropped
    assert normalize_args("read_file", {"path": "a", "file_path": "b", "junk": 1}) == {"path": "a"}
    assert normalize_args("read_file", '{"filename": "z", "start_line": "1"}') == {"path": "z", "start_line": 1}


# -- loop guard ---------------------------------------------------------------------------------------

def test_loop_detector_blocks_identical_calls():
    ld = LoopDetector()
    assert ld.check("read_file", {"path": "a.py", "start_line": 1}) is False
    assert ld.check("read_file", {"start_line": 1, "path": "a.py"}) is True  # key order irrelevant
    assert ld.check("read_file", {"path": "a.py", "start_line": 2}) is False
    ld.reset()
    assert ld.check("read_file", {"path": "a.py", "start_line": 1}) is False


def test_loop_detector_window_of_six():
    ld = LoopDetector(window=6)
    ld.check("list_files", {})
    for i in range(6):
        ld.check("read_file", {"path": f"{i}.py"})
    assert ld.check("list_files", {}) is False  # fell out of the window


class FakeClient:
    """Scripted ChatResults instead of a live Ollama."""

    def __init__(self, results: list[ChatResult]):
        self.results = list(results)
        self.calls: list[list[dict]] = []
        self.thinks: list[bool] = []
        self.tools: list[list[dict]] = []
        self.think_supported = None

    def chat(self, messages, tools, think, on_event=None):
        self.calls.append(json.loads(json.dumps(messages)))
        self.thinks.append(think)
        self.tools.append(tools)
        return self.results.pop(0)

    def list_models(self):
        return ["qwen3:4b"]

    def processor(self, model):
        return ""


def _call(name, **args):
    return {"function": {"name": name, "arguments": args}}


def test_app_blocks_repeated_tool_call_and_escalates_think(tmp_path: Path):
    from picocoder.main import App

    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    cfg = Config(workspace_root=tmp_path.resolve())
    fake = FakeClient([
        ChatResult(tool_calls=[_call("read_file", path="a.py")]),
        ChatResult(tool_calls=[_call("read_file", path="a.py")]),
        ChatResult(tool_calls=[_call("run_shell", command="exit 1")]),
        ChatResult(content="All done."),
    ])
    app = App(cfg, fake, Console(file=io.StringIO()), ask=lambda q: "y")
    app.tools._shell_runner = lambda cmd, timeout: (1, "failed")
    app.run_turn("check a.py")

    tool_msgs = [m for m in app.messages if m["role"] == "tool"]
    assert "L1: x = 1" in tool_msgs[0]["content"]
    assert tool_msgs[1]["content"].startswith("ERROR: Loop detected")
    assert tool_msgs[2]["content"].startswith("Exit code: 1")
    # thinking off for routine turns, AUTO-1 only right after the failing shell command, then off again
    assert fake.thinks == [False, False, False, True]
    assert cfg.ephemeral_think is False
    assert app.messages[-1] == {"role": "assistant", "content": "All done."}
    # /no_think present in system prompt for non-thinking calls, absent on the escalated call
    assert fake.calls[0][0]["content"].rstrip().endswith("/no_think")
    assert "/no_think" not in fake.calls[3][0]["content"]


def test_app_max_steps_pauses(tmp_path: Path):
    from picocoder.main import App

    cfg = Config(workspace_root=tmp_path.resolve(), max_steps=2)
    fake = FakeClient([
        ChatResult(tool_calls=[_call("list_files")]),
        ChatResult(tool_calls=[_call("repo_outline")]),
    ])
    questions = []
    app = App(cfg, fake, Console(file=io.StringIO()), ask=lambda q: questions.append(q) or "n")
    app.run_turn("explore")
    assert any("Max steps (2) reached" in q for q in questions)
    assert len(fake.calls) == 2


def test_app_interrupt_keeps_tool_pairing(tmp_path: Path):
    from picocoder.context_manager import check_pairing
    from picocoder.main import App

    cfg = Config(workspace_root=tmp_path.resolve())
    fake = FakeClient([ChatResult(tool_calls=[_call("run_shell", command="a"), _call("list_files")])])
    app = App(cfg, fake, Console(file=io.StringIO()), ask=lambda q: "y")

    def interrupted(cmd, timeout):
        raise KeyboardInterrupt

    app.tools._shell_runner = interrupted
    app.run_turn_safe("go")
    assert check_pairing(app.messages)
    assert app.messages[-1]["content"] == "[cancelled by user]"
