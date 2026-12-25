"""Config precedence, rules loading, prompt budget and pipe helpers."""

from __future__ import annotations

import json
from pathlib import Path

from picocoder.config import Config, load_config, parse_cli, truncate_rules
from picocoder.context_manager import estimate_tokens
from picocoder.main import build_one_shot_task, cap_piped
from picocoder.prompts import build_system_prompt
from picocoder.tools import TOOL_SCHEMAS


def test_defaults(tmp_path: Path):
    cfg, warnings = load_config(parse_cli([]), env={}, workspace_root=tmp_path)
    assert cfg.model_name == "qwen3.5:4b" and cfg.num_ctx == 4096 and cfg.max_read_lines == 200
    assert cfg.max_steps == 40 and not cfg.think_mode and not cfg.auto_approve_edits and not cfg.auto_approve_shell
    assert cfg.ollama_base_url == "http://127.0.0.1:11434"
    assert warnings == []


def test_env_then_cli_precedence(tmp_path: Path):
    env = {"PICOCODER_NUM_CTX": "6144", "PICOCODER_MODEL": "qwen3:4b", "PICOCODER_MAX_STEPS": "oops"}
    cfg, warnings = load_config(parse_cli([]), env=env, workspace_root=tmp_path)
    assert cfg.num_ctx == 6144 and cfg.model_name == "qwen3:4b" and cfg.max_steps == 40
    assert any("PICOCODER_MAX_STEPS" in w for w in warnings)
    cfg, _ = load_config(parse_cli(["--ctx", "4096", "--model", "other:1b"]), env=env, workspace_root=tmp_path)
    assert cfg.num_ctx == 4096 and cfg.model_name == "other:1b"


def test_auto_shell_only_with_dangerous_flag(tmp_path: Path):
    cfg, _ = load_config(parse_cli(["--auto-edit"]), env={}, workspace_root=tmp_path)
    assert cfg.auto_approve_edits and not cfg.auto_approve_shell
    cfg, _ = load_config(parse_cli(["--dangerously-auto-shell"]), env={}, workspace_root=tmp_path)
    assert cfg.auto_approve_shell


def test_ctx_clamped_with_warning(tmp_path: Path):
    cfg, warnings = load_config(parse_cli(["--ctx", "100"]), env={}, workspace_root=tmp_path)
    assert cfg.num_ctx == 2048 and warnings


def test_rules_loading_and_truncation(tmp_path: Path):
    (tmp_path / "AGENT.md").write_text("agent rules", encoding="utf-8")
    cfg, _ = load_config(None, env={}, workspace_root=tmp_path)
    assert cfg.rules_text == "agent rules" and cfg.rules_source == "AGENT.md"
    (tmp_path / ".picocoderrules").write_text(("line of rules\n" * 200), encoding="utf-8")
    cfg, _ = load_config(None, env={}, workspace_root=tmp_path)
    assert cfg.rules_source == ".picocoderrules"
    assert 1000 < len(cfg.rules_text) <= 1600 and cfg.rules_text.endswith("[...rules truncated]")
    assert truncate_rules("short") == "short"


def test_system_prompt_budget_and_no_think(tmp_path: Path):
    cfg = Config(workspace_root=tmp_path)
    prompt = build_system_prompt(cfg, platform="win32")
    assert estimate_tokens(prompt) < 450
    assert "PowerShell" in prompt and "rm -rf" in prompt
    assert prompt.rstrip().endswith("/no_think")
    cfg.ephemeral_think = True
    assert "/no_think" not in build_system_prompt(cfg, platform="win32")
    cfg.ephemeral_think = False
    cfg.rules_text, cfg.rules_source = "Use tabs.", ".picocoderrules"
    assert "Use tabs." in build_system_prompt(cfg)


def test_prompts_say_today(tmp_path: Path):
    import datetime
    cfg = Config(workspace_root=tmp_path)
    day = datetime.date(2026, 12, 19)
    for read_only in (False, True):
        assert "Today: 2026-12-19 (Saturday)." in build_system_prompt(cfg, platform="win32", read_only=read_only, today=day)
    assert f"Today: {datetime.date.today().isoformat()}" in build_system_prompt(cfg)


def test_tool_schemas_are_compact():
    # Regression guard: 7 schemas currently estimate ~515 tk (about 13% of a 4096 context).
    assert len(TOOL_SCHEMAS) == 7
    assert estimate_tokens(json.dumps(TOOL_SCHEMAS)) < 550


def test_pipe_helpers():
    assert cap_piped("short\n") == "short"
    long = "HEAD" + "x" * 10000 + "Traceback: final error"
    capped = cap_piped(long)
    assert len(capped) <= 3000 and capped.startswith("HEAD") and capped.endswith("final error")
    task = build_one_shot_task("fix this", "Traceback...")
    assert task.startswith("fix this") and "Piped input:" in task and "Traceback..." in task
    assert build_one_shot_task("", "err").startswith("Analyze this input")
    assert build_one_shot_task("just task", None) == "just task"
