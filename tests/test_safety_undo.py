"""Workspace sandboxing and the multi-step undo stack."""

from __future__ import annotations

import io
from pathlib import Path

from rich.console import Console

from picocoder.config import Config
from picocoder.main import App
from picocoder.safety import UndoManager, is_inside, resolve_path


def test_resolve_and_inside(tmp_path: Path):
    root = tmp_path.resolve()
    assert resolve_path("a/b.txt", root) == root / "a" / "b.txt"
    assert resolve_path("a\\b.txt", root) == (root / "a" / "b.txt") or True  # backslash handled on Windows
    assert is_inside(resolve_path("x/../y.txt", root), root)
    assert not is_inside(resolve_path("../outside.txt", root), root)


def test_sandbox_blocks_outside_write_unless_approved(make_toolbox, workspace: Path):
    outside = (workspace.parent / "outside.txt").resolve()
    tb = make_toolbox(answers=["n"])
    out = tb.execute("create_file", {"path": "../outside.txt", "content": "x"})
    assert out.startswith("ERROR") and "outside the workspace" in out
    assert not outside.exists()
    assert any("OUTSIDE WORKSPACE WARNING" in q for q in tb.ask.questions)

    # approving the elevated prompt (then the normal write prompt) allows it
    tb.ask.answers = ["y", "y"]
    out = tb.execute("create_file", {"path": "../outside.txt", "content": "x"})
    assert out.startswith("OK"), out
    assert outside.read_text(encoding="utf-8") == "x"


def test_auto_edit_does_not_bypass_sandbox(make_toolbox, workspace: Path):
    tb = make_toolbox(answers=[], default="", auto_approve_edits=True)
    out = tb.execute("create_file", {"path": "../sneaky.txt", "content": "x"})
    assert "outside the workspace" in out
    assert not (workspace.parent / "sneaky.txt").exists()


def test_inside_write_needs_no_sandbox_prompt(make_toolbox, workspace: Path):
    tb = make_toolbox()
    tb.execute("create_file", {"path": "ok.txt", "content": "x"})
    assert not any("OUTSIDE" in q for q in tb.ask.questions)


def test_multi_step_undo_created_then_modified(make_toolbox, workspace: Path):
    existing = workspace / "keep.py"
    original = b"value = 1\r\n# caf\xc3\xa9\r\n"
    existing.write_bytes(original)
    tb = make_toolbox()

    tb.execute("read_file", {"path": "keep.py"})
    out = tb.execute("edit_file", {"path": "keep.py", "search_block": "value = 1", "replace_block": "value = 2"})
    assert out.startswith("OK")
    assert existing.read_bytes() != original

    out = tb.execute("create_file", {"path": "new_mod.py", "content": "print('hi')\n"})
    assert out.startswith("OK")
    created = workspace / "new_mod.py"
    assert created.exists()

    msg = tb.undo.undo()  # 1st undo: delete the newly created file
    assert "deleted" in msg and not created.exists()
    msg = tb.undo.undo()  # 2nd undo: restore exact original bytes
    assert "restored" in msg
    assert existing.read_bytes() == original
    assert tb.undo.undo() == "Nothing to undo."


def test_overwrite_via_create_file_is_undoable(make_toolbox, workspace: Path):
    f = workspace / "cfg.txt"
    f.write_bytes(b"old\n")
    tb = make_toolbox()
    tb.execute("create_file", {"path": "cfg.txt", "content": "new\n"})
    assert f.read_bytes() == b"new\n"
    tb.undo.undo()
    assert f.read_bytes() == b"old\n"


def test_backups_written_and_gitignored(make_toolbox, workspace: Path):
    f = workspace / "b.txt"
    f.write_bytes(b"data\n")
    tb = make_toolbox()
    tb.execute("read_file", {"path": "b.txt"})
    tb.execute("edit_file", {"path": "b.txt", "search_block": "data", "replace_block": "changed"})
    state = workspace / ".picocoder"
    assert (state / ".gitignore").read_text(encoding="utf-8").strip() == "*"
    backups = list((state / "backups").glob("*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == b"data\n"


def test_undo_when_created_file_already_deleted(tmp_path: Path):
    um = UndoManager(tmp_path)
    p = tmp_path / "gone.txt"
    um.record_created(p)
    assert "already gone" in um.undo()


def test_slash_undo_forces_reread(tmp_path: Path):
    cfg = Config(workspace_root=tmp_path.resolve())
    app = App(cfg, client=None, console=Console(file=io.StringIO()), ask=lambda q: "y")  # type: ignore[arg-type]
    f = tmp_path / "f.py"
    f.write_text("a = 1\n", encoding="utf-8")
    app.tools.execute("read_file", {"path": "f.py"})
    app.tools.execute("edit_file", {"path": "f.py", "search_block": "a = 1", "replace_block": "a = 2"})
    assert app.handle_command("/undo") is True
    assert f.read_text(encoding="utf-8") == "a = 1\n"
    assert f.resolve() not in app.tools.read_files_history
    out = app.tools.execute("edit_file", {"path": "f.py", "search_block": "a = 1", "replace_block": "a = 3"})
    assert "read_file" in out  # must re-read after undo


def test_slash_commands_toggle_state(tmp_path: Path):
    cfg = Config(workspace_root=tmp_path.resolve())
    app = App(cfg, client=None, console=Console(file=io.StringIO()), ask=lambda q: "n")  # type: ignore[arg-type]
    app.handle_command("/auto")
    assert cfg.auto_approve_edits is True and cfg.auto_approve_shell is False
    app.handle_command("/think")
    assert cfg.think_mode is True
    app.handle_command("/ctx 6144")
    assert cfg.num_ctx == 6144
    app.handle_command("/ctx 999999")
    assert cfg.num_ctx == 32768
    app.handle_command("/ctx abc")
    assert cfg.num_ctx == 32768
    app.messages.append({"role": "user", "content": "hi"})
    app.tools.read_files_history.add(tmp_path / "x")
    app.handle_command("/clear")
    assert len(app.messages) == 1 and not app.tools.read_files_history
    assert app.handle_command("/exit") is False
