"""A wrong path guess, a model that repeats itself, files named in a message, and && in PowerShell 5.1."""

from __future__ import annotations

from pathlib import Path

import pytest

from picocoder.llm import ChatResult
from picocoder.tools import named_files, powershell_chains, same_name
from tests.test_long_work import Model, make_app


def _read(path):
    return ChatResult(tool_calls=[{"function": {"name": "read_file", "arguments": {"path": path}}}])


def gallery(root: Path) -> Path:
    """The folder of the terminal session: notes at the top, two empty repos and a contexts folder."""
    for folder in ("backend", "frontend", "contexts"):
        (root / folder).mkdir()
    (root / "AGENTS.md").write_text("Follow how-to-work-with-me.md.\n", encoding="utf-8")
    (root / "how-to-work-with-me.md").write_text("# How to work with me\nAsk first.\n", encoding="utf-8")
    (root / "contexts/architecture.md").write_text("# Architecture\n", encoding="utf-8")
    return root


# -- the file list ------------------------------------------------------------------------------------

def test_top_level_files_come_before_the_folders(tmp_path: Path):
    app, _ = make_app(gallery(tmp_path), Model())
    lines = app.tools.execute("list_files", {}).splitlines()[1:]
    assert lines == ["AGENTS.md", "how-to-work-with-me.md", "backend/", "contexts/", "contexts/architecture.md", "frontend/"]


# -- a wrong path -------------------------------------------------------------------------------------

def test_not_found_names_the_real_file(tmp_path: Path):
    app, _ = make_app(gallery(tmp_path), Model())
    output = app.tools.execute("read_file", {"path": "frontend/how-to-work-with-me.md"})
    assert "Did you mean `how-to-work-with-me.md`?" in output


def test_not_found_lists_several_and_nothing_when_unknown(tmp_path: Path):
    root = gallery(tmp_path)
    (root / "backend/README.md").write_text("b", encoding="utf-8")
    (root / "frontend/README.md").write_text("f", encoding="utf-8")
    app, _ = make_app(root, Model())
    assert "Files with that name: `backend/README.md`, `frontend/README.md`." in app.tools.execute("read_file", {"path": "README.md"})
    assert "Use list_files" in app.tools.execute("read_file", {"path": "nothing.md"})
    assert same_name(root, "") == []


def test_a_model_that_repeats_itself_is_stopped(tmp_path: Path):
    wrong = "frontend/how-to-work-with-me.md"
    model = Model([_read(wrong)] * 6 + [ChatResult(content="never")])
    app, out = make_app(gallery(tmp_path), model)
    app.run_turn("follow the how to work with me and align every files based on the conditions")
    text = " ".join(out.getvalue().split())
    assert len(model.calls) == 3 and "so this turn stopped" in text and wrong in text and "Max steps" not in text
    blocked = [m["content"] for m in app.messages if m.get("role") == "tool"][1]
    assert "Did you mean `how-to-work-with-me.md`?" in blocked


def test_one_repeat_is_not_stopped(tmp_path: Path):
    model = Model([_read("AGENTS.md"), _read("AGENTS.md"), _read("contexts/architecture.md"), ChatResult(content="Done.")])
    app, out = make_app(gallery(tmp_path), model)
    app.run_turn("check the files")
    assert "Done." in out.getvalue() and "turn stopped" not in out.getvalue()


# -- files named in a message ------------------------------------------------------------------------

@pytest.mark.parametrize("message, expected", [
    ("follow the how to work with me and align every files", ["how-to-work-with-me.md"]),
    ("Follow How-To-Work-With-Me.md please", ["how-to-work-with-me.md"]),
    ("update architecture.md with the decisions", ["contexts/architecture.md"]),
    ("read AGENTS.md first", ["AGENTS.md"]),
    ("write the architecture for the agents", []),  # one-word names count only with their extension
    ("how to work with this code", []),
])
def test_files_named_in_a_message(tmp_path: Path, message, expected):
    assert named_files(gallery(tmp_path), message) == expected


def test_the_model_gets_the_path_of_a_named_file(tmp_path: Path):
    model = Model([ChatResult(content="ok")])
    app, _ = make_app(gallery(tmp_path), model)
    app.run_turn("follow the how to work with me")
    assert "the files you mean are at `how-to-work-with-me.md`" in model.calls[0][-1]["content"]


# -- && and || in Windows PowerShell 5.1 ---------------------------------------------------------------

@pytest.mark.parametrize("command, expected", [
    ('cd "C:\\a b" && git init', 'cd "C:\\a b"; if ($?) { git init }'),
    ("npm test || echo failed", "npm test; if (-not $?) { echo failed }"),
    ("a && b && c", "a; if ($?) { b; if ($?) { c } }"),
    ("git commit -m 'this && that'", "git commit -m 'this && that'"),
    ("dir", "dir"),
    ("a && b; echo end; c && d", "a; if ($?) { b }; echo end; c; if ($?) { d }"),
    ("if ($x) { a && b }", "if ($x) { a && b }"),  # inside { } it is left alone
])
def test_powershell_chains(command, expected):
    assert powershell_chains(command) == expected


def test_the_same_file_by_another_path_is_a_repeat(tmp_path: Path):
    root = gallery(tmp_path)
    model = Model([_read("how-to-work-with-me.md"), _read(str(root / "how-to-work-with-me.md")), ChatResult(content="Done.")])
    app, _ = make_app(root, model)
    app.run_turn("read it")
    tools = [m["content"] for m in app.messages if m.get("role") == "tool"]
    assert tools[0].startswith("L1:") and "Loop detected" in tools[1]


def test_asking_again_after_pruning_is_no_loop(tmp_path: Path, monkeypatch):
    import picocoder.main as main
    real = main.prune_messages
    calls = {"n": 0}

    def prune(messages, budget):
        calls["n"] += 1
        pruned, stats = real(messages, budget)
        return pruned, {**stats, "evicted": 1 if calls["n"] == 3 else 0}

    monkeypatch.setattr(main, "prune_messages", prune)
    model = Model([_read("AGENTS.md"), _read("AGENTS.md"), _read("AGENTS.md"), ChatResult(content="Done.")])
    app, out = make_app(gallery(tmp_path), model)
    app.run_turn("read it")
    assert "turn stopped" not in out.getvalue() and "Done." in out.getvalue()
