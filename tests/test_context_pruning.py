"""Sliding-window pruning that keeps messages[0], messages[1] and assistant(tool_calls) <-> tool pairing."""

from __future__ import annotations

from pathlib import Path

from picocoder.config import Config
from picocoder.context_manager import (
    check_pairing,
    estimate_tokens,
    format_status,
    get_repo_outline,
    prune_messages,
    total_tokens,
)


def tc(name: str, **args) -> dict:
    return {"function": {"name": name, "arguments": args}}


def build_conversation(rounds: int = 12, tool_size: int = 3000) -> list[dict]:
    msgs = [
        {"role": "system", "content": "You are picocoder. " * 20},
        {"role": "user", "content": "Pinned goal: refactor app.py"},
    ]
    for i in range(rounds):
        msgs.append({
            "role": "assistant",
            "content": f"<think>{'reasoning ' * 50}</think>Reading part {i}",
            "tool_calls": [tc("read_file", path=f"file{i}.py"), tc("search_code", query=f"q{i}")],
        })
        msgs.append({"role": "tool", "content": "\n".join(["x" * 60] * (tool_size // 60)), "tool_name": "read_file"})
        msgs.append({"role": "tool", "content": "match " * 200, "tool_name": "search_code"})
        if i % 3 == 2:
            msgs.append({"role": "user", "content": f"follow-up {i}"})
            msgs.append({"role": "assistant", "content": f"ok {i}"})
    return msgs


def test_estimate_tokens():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 35) == 10


def test_under_budget_is_untouched():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    out, stats = prune_messages(msgs, 4096)
    assert out == msgs and stats["evicted"] == 0 and stats["compressed"] == 0


def test_pruning_gets_under_75_percent_and_keeps_invariants():
    msgs = build_conversation()
    num_ctx = 4096
    assert total_tokens(msgs) > num_ctx  # heavily over budget
    out, stats = prune_messages(msgs, num_ctx)
    assert total_tokens(out) <= int(num_ctx * 0.75)
    assert stats["after"] == total_tokens(out)
    assert out[0] == msgs[0]
    assert out[1] == msgs[1]
    assert check_pairing(out)
    # the most recent 6 messages are untouched
    assert out[-6:] == msgs[-6:]
    # the input list is not mutated
    assert msgs[3]["content"].startswith("xxxx")


def test_phase1_compresses_before_evicting():
    msgs = build_conversation(rounds=4, tool_size=2400)
    num_ctx = 4096
    before = total_tokens(msgs)
    out, stats = prune_messages(msgs, num_ctx)
    assert stats["compressed"] > 0
    assert before > int(num_ctx * 0.75)
    placeholders = [m["content"] for m in out if m["role"] == "tool" and m["content"].startswith("[Pruned earlier")]
    assert placeholders
    assert any("read_file('file0.py')" in p for p in placeholders)
    # <think> stripped from old (fully outside the recent window) assistant turns
    first_assistant = next(m for m in out[2:] if m["role"] == "assistant")
    assert first_assistant["content"] == "Reading part 0"
    with_think_before = sum("<think>" in (m.get("content") or "") for m in msgs)
    with_think_after = sum("<think>" in (m.get("content") or "") for m in out)
    assert with_think_after < with_think_before
    assert check_pairing(out)


def test_eviction_never_orphans_tool_messages():
    for keep_recent in range(1, 9):
        msgs = build_conversation(rounds=10)
        out, _ = prune_messages(msgs, 2048, keep_recent=keep_recent)
        assert check_pairing(out), f"broken pairing with keep_recent={keep_recent}"
        assert out[0] == msgs[0] and out[1] == msgs[1]


def test_recent_window_straddling_a_group_keeps_whole_group():
    msgs = build_conversation(rounds=3)
    # make the last group an assistant with 7 tool results so keep_recent=6 cuts into it
    msgs.append({"role": "assistant", "content": "", "tool_calls": [tc("read_file", path=f"r{i}") for i in range(7)]})
    msgs += [{"role": "tool", "content": "y" * 50, "tool_name": "read_file"} for _ in range(7)]
    out, _ = prune_messages(msgs, 2048)
    assert check_pairing(out)
    assert out[-8:] == msgs[-8:]


def test_check_pairing_detects_breakage():
    good = [{"role": "assistant", "tool_calls": [tc("a")]}, {"role": "tool", "content": "r"}]
    assert check_pairing(good)
    assert not check_pairing(good[:1])
    assert not check_pairing(good[1:])


def test_status_bar_format(tmp_path: Path):
    cfg = Config(workspace_root=tmp_path)
    assert format_status(cfg, 1840) == "[Model: qwen3.5:4b | Think: OFF | Context: 1,840 / 4,096 tk | Auto: OFF]"
    cfg.ephemeral_think = True
    assert "Think: AUTO-1" in format_status(cfg, 1)
    cfg.think_mode = True
    cfg.auto_approve_edits = True
    assert "Think: ON" in format_status(cfg, 1) and "Auto: EDITS" in format_status(cfg, 1)


def test_repo_outline_language_agnostic_and_capped(tmp_path: Path):
    (tmp_path / "app.py").write_text("import os\n\ndef parse_args(argv):\n    pass\n\nclass Runner:\n    def go(self):\n        pass\n", encoding="utf-8")
    (tmp_path / "web.ts").write_text("export function render(x: number) {\n}\nexport interface Props {}\n", encoding="utf-8")
    (tmp_path / "tool.ps1").write_text("function Get-Thing {\n}\n", encoding="utf-8")
    (tmp_path / "main.go").write_text("package main\nfunc main() {\n}\ntype Server struct {\n}\n", encoding="utf-8")
    (tmp_path / "lib.rs").write_text("pub fn run() {}\nstruct Inner;\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Title\nText\n## Usage\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("function hidden() {}\n", encoding="utf-8")
    out = get_repo_outline(tmp_path)
    assert "L3: def parse_args(argv)" in out
    assert "L6: class Runner" in out
    assert "def go" not in out  # top-level only
    assert "export function render" in out and "export interface Props" in out
    assert "function Get-Thing" in out
    assert "func main()" in out and "type Server struct" in out
    assert "pub fn run()" in out
    assert "# Title" in out and "## Usage" in out
    assert "hidden" not in out

    for i in range(100):
        (tmp_path / f"m{i:03d}.py").write_text("".join(f"def func_{j}():\n    pass\n" for j in range(20)), encoding="utf-8")
    big = get_repo_outline(tmp_path, max_tokens=400)
    assert estimate_tokens(big) <= 400 + 20  # cap plus the truncation note
    assert "outline truncated" in big
