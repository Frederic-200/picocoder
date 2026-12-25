"""/steps: a saved step limit (default 40, off = none) and a pause after failed steps in a row."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from picocoder.config import DEFAULT_MAX_STEPS, Config, load_config, parse_cli, parse_steps
from picocoder.llm import ChatResult
from picocoder.main import ERROR_STREAK, App, failed_result


class Script:
    """Scripted model replies instead of a live Ollama."""

    def __init__(self, results: list[ChatResult]):
        self.results = list(results)
        self.calls = 0
        self.think_supported = None

    def chat(self, messages, tools, think, on_event=None):
        self.calls += 1
        return self.results.pop(0)

    def list_models(self):
        return ["qwen3.5:4b"]

    def processor(self, model):
        return ""


def call(name: str, **args) -> ChatResult:
    return ChatResult(tool_calls=[{"function": {"name": name, "arguments": args}}])


def make_app(tmp_path: Path, results: list[ChatResult], answer: str = "n", **cfg_values):
    out = io.StringIO()
    questions: list[str] = []
    cfg = Config(workspace_root=tmp_path.resolve(), auto_approve_shell=True, auto_safe_shell=True, **cfg_values)
    app = App(cfg, Script(results), Console(file=out, width=200), ask=lambda q: questions.append(q) or answer)
    return app, out, questions


# -- the setting --------------------------------------------------------------------------
@pytest.mark.parametrize("text, value", [
    ("40", 40), ("0", 0), ("off", 0), ("OFF", 0), ("none", 0), (" 7 ", 7), (12, 12),
    ("-3", None), ("lots", None), ("", None), (True, None), ("1.5", None),
])
def test_parse_steps(text, value):
    assert parse_steps(text) == value


def test_default_is_40(tmp_path: Path):
    cfg, warnings = load_config(parse_cli([]), env={}, workspace_root=tmp_path)
    assert cfg.max_steps == DEFAULT_MAX_STEPS == 40 and warnings == []


def test_flag_and_env_accept_off(tmp_path: Path):
    cfg, warnings = load_config(parse_cli(["--max-steps", "off"]), env={}, workspace_root=tmp_path)
    assert cfg.max_steps == 0 and warnings == []
    cfg, warnings = load_config(None, env={"PICOCODER_MAX_STEPS": "off"}, workspace_root=tmp_path)
    assert cfg.max_steps == 0 and warnings == []
    cfg, warnings = load_config(parse_cli(["--max-steps", "many"]), env={}, workspace_root=tmp_path)
    assert cfg.max_steps == 40 and any("--max-steps" in w for w in warnings)


def test_order_flag_env_saved_default(tmp_path: Path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"max_steps": 0}), encoding="utf-8")
    assert load_config(None, env={}, workspace_root=tmp_path, settings_file=settings)[0].max_steps == 0
    env = {"PICOCODER_MAX_STEPS": "25"}
    assert load_config(None, env=env, workspace_root=tmp_path, settings_file=settings)[0].max_steps == 25
    args = parse_cli(["--max-steps", "60"])
    assert load_config(args, env=env, workspace_root=tmp_path, settings_file=settings)[0].max_steps == 60


@pytest.mark.parametrize("saved, steps, warned", [
    ("off", 40, "not a whole number"), (True, 40, "not a whole number"), (-1, 40, "not a whole number"),
    (5000, 1000, "above 1000"), (None, 40, ""),
])
def test_bad_saved_values(tmp_path: Path, saved, steps, warned):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"max_steps": saved} if saved is not None else {}), encoding="utf-8")
    config, warnings = load_config(None, env={}, workspace_root=tmp_path, settings_file=settings)
    assert config.max_steps == steps
    assert any(warned in w for w in warnings) if warned else warnings == []


# -- /steps -------------------------------------------------------------------------------
def test_steps_command_saves_and_keeps_the_rest(tmp_path: Path):
    settings = tmp_path / "home" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"models": {"code": "qwen2.5-coder:3b"}, "auto": "on", "num_ctx": 10000}), encoding="utf-8")
    app, out, _ = make_app(tmp_path, [], settings_file=settings)
    app.handle_command("/steps 60")
    assert app.config.max_steps == 60 and "max steps = 60 (saved for all projects)" in out.getvalue()
    assert json.loads(settings.read_text(encoding="utf-8")) == {
        "models": {"code": "qwen2.5-coder:3b"}, "auto": "on", "num_ctx": 10000, "max_steps": 60}
    app.handle_command("/steps off")
    assert app.config.max_steps == 0 and "max steps = off" in out.getvalue()
    config, warnings = load_config(None, env={}, workspace_root=tmp_path, settings_file=settings)
    assert config.max_steps == 0 and warnings == [] and config.num_ctx == 10000


def test_steps_command_shows_usage_and_clamps(tmp_path: Path):
    app, out, _ = make_app(tmp_path, [])
    app.handle_command("/steps")
    app.handle_command("/steps lots")
    assert out.getvalue().count("Usage: /steps <number|off>   (now 40") == 2 and app.config.max_steps == 40
    app.handle_command("/steps 5000")
    assert app.config.max_steps == 1000 and "clamped from 5,000" in out.getvalue()
    assert "(this session only)" in out.getvalue()


def test_steps_file_that_cannot_be_written(tmp_path: Path):
    settings = tmp_path / "settings.json"
    settings.mkdir()
    app, out, _ = make_app(tmp_path, [], settings_file=settings)
    app.handle_command("/steps 30")
    text = out.getvalue()
    assert app.config.max_steps == 30 and "only counts until you close picocoder" in text and "saved for all" not in text


def test_steps_is_in_help(tmp_path: Path):
    app, out, _ = make_app(tmp_path, [])
    app.handle_command("/help")
    assert "/steps [n|off]" in out.getvalue()


# -- the step pause -----------------------------------------------------------------------
def test_off_never_pauses(tmp_path: Path):
    for i in range(60):
        (tmp_path / f"f{i}.py").write_text(f"x = {i}\n", encoding="utf-8")
    results = [call("read_file", path=f"f{i}.py") for i in range(60)] + [ChatResult(content="Read them all.")]
    app, _, questions = make_app(tmp_path, results, max_steps=0)
    app.run_turn("read every file")
    assert questions == [] and app.messages[-1] == {"role": "assistant", "content": "Read them all."}


def test_limit_still_pauses(tmp_path: Path):
    for i in range(5):
        (tmp_path / f"f{i}.py").write_text("x = 1\n", encoding="utf-8")
    app, out, questions = make_app(tmp_path, [call("read_file", path=f"f{i}.py") for i in range(5)], max_steps=3)
    app.run_turn("read")
    assert questions == ["[Max steps (3) reached. Continue? y/N] "]
    assert "/steps changes the limit" in out.getvalue()


# -- the error brake ----------------------------------------------------------------------
@pytest.mark.parametrize("name, output, failed", [
    ("read_file", "ERROR: file not found: a.py", True),
    ("edit_file", "ERROR: Loop detected — you already called this", True),
    ("run_shell", "Exit code: 1\nfailed", True),
    ("run_shell", "Exit code: 124\n[ERROR: command timed out after 60s]", True),
    ("run_shell", "Exit code: 0\nok", False),
    ("run_shell", "Exit code: 0", False),
    ("read_file", "L1: x = 1", False),
    ("run_shell", "Command rejected by the user. Do not retry it; ask or choose another approach.", None),
    ("edit_file", "Edit rejected by the user. Ask what they want instead, or try a different change.", None),
    ("write_file", "File write rejected by the user.", None),
])
def test_failed_result(name, output, failed):
    assert failed_result(name, output) is failed


def failing_commands(n: int) -> list[ChatResult]:
    return [call("run_shell", command=f"echo try{i}") for i in range(n)]


def test_four_failures_in_a_row_ask_and_no_stops(tmp_path: Path):
    app, out, questions = make_app(tmp_path, failing_commands(ERROR_STREAK) + [ChatResult(content="never")], max_steps=0)
    app.tools._shell_runner = lambda cmd, timeout: (1, "npm ERR! something broke")
    app.run_turn("build it")
    assert questions == ["[Continue? y/N] "]
    text = out.getvalue()
    assert "The last 4 steps all failed. Last one:" in text and "Exit code: 1" in text and "Paused." in text
    assert app.client.calls == ERROR_STREAK


def test_yes_goes_on_and_the_count_starts_again(tmp_path: Path):
    results = failing_commands(ERROR_STREAK + 2) + [ChatResult(content="Gave up.")]
    app, _, questions = make_app(tmp_path, results, answer="y", max_steps=0)
    app.tools._shell_runner = lambda cmd, timeout: (1, "failed")
    app.run_turn("build it")
    assert questions == ["[Continue? y/N] "]  # 2 more failures after yes: not 4 yet
    assert app.messages[-1]["content"] == "Gave up."


def test_a_success_resets_the_count(tmp_path: Path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    results = failing_commands(3) + [call("read_file", path="a.py")] + [
        call("run_shell", command=f"echo again{i}") for i in range(3)] + [ChatResult(content="Done.")]
    app, _, questions = make_app(tmp_path, results, max_steps=0)
    app.tools._shell_runner = lambda cmd, timeout: (1, "failed")
    app.run_turn("try")
    assert questions == [] and app.messages[-1]["content"] == "Done."


def test_user_refusals_do_not_count(tmp_path: Path):
    results = failing_commands(3) + [ChatResult(content="Stopped.")]
    app, _, questions = make_app(tmp_path, results, max_steps=0)
    app.config.auto_approve_shell = app.config.auto_safe_shell = False  # every command asks; the user says no
    app.run_turn("try")
    assert all(q.startswith("Run this command") for q in questions) and len(questions) == 3
    assert app.messages[-1]["content"] == "Stopped."


def test_brake_works_with_a_limit_too(tmp_path: Path):
    app, _, questions = make_app(tmp_path, failing_commands(ERROR_STREAK), max_steps=40)
    app.tools._shell_runner = lambda cmd, timeout: (2, "failed")
    app.run_turn("build it")
    assert questions == ["[Continue? y/N] "]
