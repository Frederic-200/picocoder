"""read_file / edit_file / create_file behaviour, CRLF preservation and the 3-tier matcher."""

from __future__ import annotations

from pathlib import Path

from picocoder.tools import find_and_replace, strip_line_prefixes, truncate_output


# -- read-before-edit guard ---------------------------------------------------------

def test_edit_requires_read_first(make_toolbox, workspace: Path):
    f = workspace / "app.py"
    f.write_text("x = 1\ny = 2\n", encoding="utf-8")
    tb = make_toolbox()
    out = tb.execute("edit_file", {"path": "app.py", "search_block": "x = 1", "replace_block": "x = 10"})
    assert out.startswith("ERROR") and "read_file" in out
    assert f.read_text(encoding="utf-8") == "x = 1\ny = 2\n"

    tb.execute("read_file", {"path": "app.py"})
    out = tb.execute("edit_file", {"path": "app.py", "search_block": "x = 1", "replace_block": "x = 10"})
    assert out.startswith("OK"), out
    assert f.read_text(encoding="utf-8") == "x = 10\ny = 2\n"
    # post-edit snippet with updated line numbers
    assert "L1: x = 10" in out


def test_create_file_registers_read_history(make_toolbox, workspace: Path):
    tb = make_toolbox()
    out = tb.execute("create_file", {"path": "sub/new.ps1", "content": "Write-Output 'a'\nWrite-Output 'b'\n"})
    assert out.startswith("OK"), out
    target = (workspace / "sub" / "new.ps1").resolve()
    assert target in tb.read_files_history
    out = tb.execute("edit_file", {"path": "sub/new.ps1", "search_block": "Write-Output 'b'", "replace_block": "Write-Output 'c'"})
    assert out.startswith("OK"), out
    assert target.read_text(encoding="utf-8") == "Write-Output 'a'\nWrite-Output 'c'\n"


def test_forward_slash_paths_resolve(make_toolbox, workspace: Path):
    (workspace / "a" / "b").mkdir(parents=True)
    (workspace / "a" / "b" / "c.txt").write_text("hello\n", encoding="utf-8")
    tb = make_toolbox()
    out = tb.execute("read_file", {"path": "a/b/c.txt"})
    assert "L1: hello" in out
    assert "--- Showing lines 1-1 of 1 ---" in out


# -- line endings -----------------------------------------------------------------------

def test_crlf_preserved(make_toolbox, workspace: Path):
    f = workspace / "win.ps1"
    f.write_bytes(b"$a = 1\r\n$b = 2\r\n$c = 3\r\n")
    tb = make_toolbox()
    tb.execute("read_file", {"path": "win.ps1"})
    out = tb.execute("edit_file", {"path": "win.ps1", "search_block": "$b = 2\n", "replace_block": "$b = 20\n$b2 = 21\n"})
    assert out.startswith("OK"), out
    data = f.read_bytes()
    assert data == b"$a = 1\r\n$b = 20\r\n$b2 = 21\r\n$c = 3\r\n"
    assert b"\n" not in data.replace(b"\r\n", b"")


def test_crlf_search_block_from_model_matches_crlf_file(make_toolbox, workspace: Path):
    f = workspace / "x.bat"
    f.write_bytes(b"@echo off\r\necho one\r\necho two\r\n")
    tb = make_toolbox()
    tb.execute("read_file", {"path": "x.bat"})
    out = tb.execute("edit_file", {"path": "x.bat", "search_block": "echo one\r\necho two", "replace_block": "echo 1\r\necho 2"})
    assert out.startswith("OK"), out
    assert f.read_bytes() == b"@echo off\r\necho 1\r\necho 2\r\n"


def test_utf8_bom_hidden_and_preserved(make_toolbox, workspace: Path):
    f = workspace / "bom.ps1"
    f.write_bytes(b"\xef\xbb\xbf$x = 1\r\n$y = 2\r\n")  # what Windows PowerShell 5.1 writes
    tb = make_toolbox()
    out = tb.execute("read_file", {"path": "bom.ps1"})
    assert out.splitlines()[0] == "L1: $x = 1"
    out = tb.execute("edit_file", {"path": "bom.ps1", "search_block": "  $x = 1\n  $y = 2", "replace_block": "$x = 5\n$y = 2"})
    assert out.startswith("OK"), out
    assert f.read_bytes() == b"\xef\xbb\xbf$x = 5\r\n$y = 2\r\n"


def test_lf_preserved(make_toolbox, workspace: Path):
    f = workspace / "unix.sh"
    f.write_bytes(b"a=1\nb=2\n")
    tb = make_toolbox()
    tb.execute("read_file", {"path": "unix.sh"})
    tb.execute("edit_file", {"path": "unix.sh", "search_block": "b=2", "replace_block": "b=3\nc=4"})
    assert f.read_bytes() == b"a=1\nb=3\nc=4\n"


# -- fuzzy tiers -----------------------------------------------------------------------------

def test_tier2_trailing_whitespace(make_toolbox, workspace: Path):
    f = workspace / "t2.py"
    f.write_text("def a():   \n    return 1  \n\ndef b():\n    return 2\n", encoding="utf-8")
    tb = make_toolbox()
    tb.execute("read_file", {"path": "t2.py"})
    out = tb.execute("edit_file", {"path": "t2.py", "search_block": "def a():\n    return 1", "replace_block": "def a():\n    return 11"})
    assert "trailing-whitespace" in out, out
    assert f.read_text(encoding="utf-8") == "def a():\n    return 11\n\ndef b():\n    return 2\n"


def test_tier3_indentation_reindents(make_toolbox, workspace: Path):
    f = workspace / "t3.py"
    f.write_text("class A:\n    def m(self):\n        x = 1\n        return x\n", encoding="utf-8")
    tb = make_toolbox()
    tb.execute("read_file", {"path": "t3.py"})
    out = tb.execute(
        "edit_file",
        {"path": "t3.py", "search_block": "x = 1\nreturn x", "replace_block": "x = 2\nif x:\n    return x\nreturn 0"},
    )
    assert "indentation-flexible" in out, out
    assert f.read_text(encoding="utf-8") == (
        "class A:\n    def m(self):\n        x = 2\n        if x:\n            return x\n        return 0\n"
    )


def test_tier3_with_over_indented_search():
    content = "def f():\n    a = 1\n    b = 2\n"
    r = find_and_replace(content, "        a = 1\n        b = 2", "        a = 5\n        b = 6")
    assert r.tier == 3 and r.count == 1
    assert r.new_text == "def f():\n    a = 5\n    b = 6\n"


def test_ambiguous_match_rejected(make_toolbox, workspace: Path):
    f = workspace / "dup.py"
    original = "def a():\n    pass\n\ndef b():\n    pass\n"
    f.write_text(original, encoding="utf-8")
    tb = make_toolbox()
    tb.execute("read_file", {"path": "dup.py"})
    out = tb.execute("edit_file", {"path": "dup.py", "search_block": "    pass", "replace_block": "    return 1"})
    assert out.startswith("ERROR") and "2 places" in out and "surrounding" in out
    assert f.read_text(encoding="utf-8") == original


def test_ambiguous_at_tier2_rejected():
    content = "x = 1  \ny = 2\nx = 1 \ny = 2\n"
    r = find_and_replace(content, "x = 1\ny = 2", "z")
    assert r.count == 2 and r.tier == 2 and r.candidates == [1, 3]


def test_no_match_sets_ephemeral_think_and_diagnoses(make_toolbox, workspace: Path):
    f = workspace / "nm.py"
    f.write_text("def compute_total(items):\n    return sum(items)\n", encoding="utf-8")
    tb = make_toolbox()
    tb.execute("read_file", {"path": "nm.py"})
    assert tb.config.ephemeral_think is False
    out = tb.execute("edit_file", {"path": "nm.py", "search_block": "def compute_totals(item):", "replace_block": "x"})
    assert out.startswith("ERROR") and "not found" in out
    assert "Closest lines: L1" in out
    assert tb.config.ephemeral_think is True


def test_empty_search_block_rejected(make_toolbox, workspace: Path):
    (workspace / "e.py").write_text("a\n", encoding="utf-8")
    tb = make_toolbox()
    tb.execute("read_file", {"path": "e.py"})
    out = tb.execute("edit_file", {"path": "e.py", "search_block": "   ", "replace_block": "b"})
    assert out.startswith("ERROR") and "empty" in out


def test_line_prefixes_copied_from_read_file_are_stripped(make_toolbox, workspace: Path):
    f = workspace / "p.py"
    f.write_text("a = 1\nb = 2\n", encoding="utf-8")
    tb = make_toolbox()
    tb.execute("read_file", {"path": "p.py"})
    out = tb.execute("edit_file", {"path": "p.py", "search_block": "L2: b = 2", "replace_block": "L2: b = 3"})
    assert out.startswith("OK"), out
    assert f.read_text(encoding="utf-8") == "a = 1\nb = 3\n"
    assert strip_line_prefixes("L1: x\nL2:  y") == "x\n y"


def test_rejected_edit_leaves_file(make_toolbox, workspace: Path):
    f = workspace / "r.py"
    f.write_text("a = 1\n", encoding="utf-8")
    tb = make_toolbox(answers=["n"])
    tb.execute("read_file", {"path": "r.py"})
    out = tb.execute("edit_file", {"path": "r.py", "search_block": "a = 1", "replace_block": "a = 2"})
    assert "rejected" in out
    assert f.read_text(encoding="utf-8") == "a = 1\n"
    assert len(tb.undo) == 0


def test_always_answer_enables_auto_edit(make_toolbox, workspace: Path):
    f = workspace / "al.py"
    f.write_text("a = 1\nb = 1\n", encoding="utf-8")
    tb = make_toolbox(answers=["a"], default="n")
    tb.execute("read_file", {"path": "al.py"})
    tb.execute("edit_file", {"path": "al.py", "search_block": "a = 1", "replace_block": "a = 2"})
    assert tb.config.auto_approve_edits is True
    out = tb.execute("edit_file", {"path": "al.py", "search_block": "b = 1", "replace_block": "b = 2"})
    assert out.startswith("OK")
    assert len(tb.ask.questions) == 1  # second edit auto-approved


# -- read_file range handling -------------------------------------------------------------------

def test_read_file_clamps_and_footer(make_toolbox, workspace: Path):
    (workspace / "big.txt").write_text("\n".join(f"line {i}" for i in range(1, 501)) + "\n", encoding="utf-8")
    tb = make_toolbox(max_read_lines=50)
    out = tb.execute("read_file", {"path": "big.txt", "start_line": 10, "end_line": 400})
    assert out.splitlines()[0] == "L10: line 10"
    assert "--- Showing lines 10-59 of 500 ---" in out
    out = tb.execute("read_file", {"path": "big.txt", "start_line": 900})
    assert out.startswith("ERROR") and "past the end" in out


def test_read_empty_and_binary(make_toolbox, workspace: Path):
    (workspace / "empty.txt").write_text("", encoding="utf-8")
    (workspace / "bin.dat").write_bytes(b"\x00\x01\x02")
    tb = make_toolbox()
    assert "is empty" in tb.execute("read_file", {"path": "empty.txt"})
    assert "binary" in tb.execute("read_file", {"path": "bin.dat"})
    assert "not found" in tb.execute("read_file", {"path": "nope.txt"})


# -- other tools ---------------------------------------------------------------------------------

def test_list_files_ignores_and_caps(make_toolbox, workspace: Path):
    (workspace / ".git").mkdir()
    (workspace / ".git" / "HEAD").write_text("x", encoding="utf-8")
    (workspace / "node_modules").mkdir()
    (workspace / "src").mkdir()
    (workspace / "src" / "main.py").write_text("", encoding="utf-8")
    for i in range(200):
        (workspace / f"f{i:03d}.txt").write_text("", encoding="utf-8")
    tb = make_toolbox()
    out = tb.execute("list_files", {})
    assert ".git" not in out and "node_modules" not in out
    assert "truncated" in out
    out = tb.execute("list_files", {"directory": "src"})
    assert "main.py" in out


def test_search_code_python_fallback(make_toolbox, workspace: Path, monkeypatch):
    import picocoder.tools as tools_mod

    monkeypatch.setattr(tools_mod.shutil, "which", lambda name: None)
    (workspace / "a.py").write_text("def Hello():\n    pass\n", encoding="utf-8")
    (workspace / "b.bin").write_bytes(b"hello\x00world")
    tb = make_toolbox()
    out = tb.execute("search_code", {"query": "hello"})
    assert "a.py:1:" in out and "b.bin" not in out
    out = tb.execute("search_code", {"query": "Hello("})  # invalid regex -> literal search
    assert "a.py:1:" in out


def test_run_shell_confirmation_and_escalation(make_toolbox):
    calls = []

    def fake_runner(cmd, timeout):
        calls.append(cmd)
        return (1, "boom" * 1000)

    tb = make_toolbox(answers=["n"], shell_runner=fake_runner)
    out = tb.execute("run_shell", {"command": "Remove-Item x"})
    assert "rejected" in out and calls == []

    tb.ask.answers = ["y"]
    out = tb.execute("run_shell", {"command": "python broken.py"})
    assert out.startswith("Exit code: 1")
    assert "...[truncated]..." in out
    assert tb.config.ephemeral_think is True


def test_auto_edit_never_auto_approves_shell(make_toolbox):
    tb = make_toolbox(answers=["n"], shell_runner=lambda c, t: (0, "ok"), auto_approve_edits=True)
    out = tb.execute("run_shell", {"command": "Get-ChildItem"})
    assert "rejected" in out


def test_truncate_output_keeps_head_and_tail():
    text = "H" * 600 + "M" * 5000 + "T" * 1600
    out = truncate_output(text)
    assert out.startswith("H" * 600) and out.endswith("T" * 1600) and "[truncated]" in out
    assert truncate_output("short") == "short"


def test_unknown_tool_and_bad_args(make_toolbox):
    tb = make_toolbox()
    assert "unknown tool" in tb.execute("delete_everything", {})
    assert "bad arguments" in tb.execute("read_file", {"nonsense": 1})
