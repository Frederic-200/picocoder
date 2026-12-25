"""The 7 core tools, the CRLF-preserving 3-tier fuzzy matcher and read-history state sync."""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import codecs
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from rich.text import Text

from picocoder.command_check import AwsCommands, aws_help, command_problems
from picocoder.command_check import words as command_words
from picocoder.command_safety import LONG_TIMEOUT, help_only, slow_command
from picocoder.config import Config
from picocoder.context_manager import IGNORE_DIRS, get_repo_outline, iter_files
from picocoder.display import ShellView, live_view
from picocoder.safety import Safety, UndoManager, rel_display, resolve_path

LIST_MAX_ENTRIES = 150
SEARCH_MAX_MATCHES = 30
SHELL_MAX_CHARS = 2200
SHELL_HEAD = 600
SHELL_TAIL = 1600
SNIPPET_LINES = 10
HELP_CHARS = 3000  # help output keeps its start, where the options are
BINARY_SNIFF = 4096
TIMEOUT_MARK = "[ERROR: command timed out after"
_ANSI_CODES = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")


def _fn(name: str, desc: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


_S = {"type": "string"}
_I = {"type": "integer"}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    _fn("list_files", "List files as a tree.", {"directory": _S, "max_depth": _I}, []),
    _fn("repo_outline", "Symbol map (classes, functions, headers) with line numbers.", {"path": _S}, []),
    _fn("search_code", "Search text/regex in files. Returns file:line: snippet.", {"query": _S, "path": _S}, ["query"]),
    _fn("read_file", "Read lines of a file (numbered).", {"path": _S, "start_line": _I, "end_line": _I}, ["path"]),
    _fn(
        "edit_file",
        "Replace a unique exact block of lines in a file.",
        {"path": _S, "search_block": _S, "replace_block": _S},
        ["path", "search_block", "replace_block"],
    ),
    _fn("create_file", "Create or overwrite a file.", {"path": _S, "content": _S}, ["path", "content"]),
    _fn("run_shell", "Run a shell command (PowerShell on Windows).", {"command": _S}, ["command"]),
]

TOOL_NAMES = frozenset(s["function"]["name"] for s in TOOL_SCHEMAS)
WRITE_TOOLS = frozenset({"edit_file", "create_file"})
READ_ONLY_SCHEMAS = [s for s in TOOL_SCHEMAS if s["function"]["name"] not in WRITE_TOOLS]


# -- helpers ---------------------------------------------------------------------

def is_binary(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return b"\x00" in fh.read(BINARY_SNIFF)
    except OSError:
        return False


@dataclass
class FileFormat:
    crlf: bool = False
    bom: bool = False  # UTF-8 BOM (Windows PowerShell 5.1 writes one by default)


def read_text(path: Path) -> tuple[str, FileFormat]:
    """Return (text normalized to \\n without BOM, original format)."""
    data = path.read_bytes()
    bom = data.startswith(b"\xef\xbb\xbf")
    raw = data[3:].decode("utf-8", errors="replace") if bom else data.decode("utf-8", errors="replace")
    crlf = "\r\n" in raw
    return raw.replace("\r\n", "\n"), FileFormat(crlf, bom)


def write_text(path: Path, text: str, fmt: FileFormat | None = None) -> None:
    """Write UTF-8, restoring the file's line endings and BOM (no newline translation)."""
    fmt = fmt or FileFormat()
    text = text.replace("\r\n", "\n")
    if fmt.crlf:
        text = text.replace("\n", "\r\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig" if fmt.bom else "utf-8", errors="replace", newline="") as fh:
        fh.write(text)


def truncate_output(text: str, limit: int = SHELL_MAX_CHARS, head: int = SHELL_HEAD, tail: int = SHELL_TAIL) -> str:
    if len(text) <= limit:
        return text
    return text[:head] + "\n...[truncated]...\n" + text[-tail:]


def numbered(lines: list[str], start: int) -> str:
    return "\n".join(f"L{start + i}: {line}" for i, line in enumerate(lines))


_LPREFIX = re.compile(r"^L\d+: ?")


def strip_line_prefixes(block: str) -> str:
    """Small models sometimes copy `L12: ` prefixes from read_file into search blocks."""
    lines = block.split("\n")
    nonempty = [l for l in lines if l.strip()]
    if nonempty and all(_LPREFIX.match(l) for l in nonempty):
        return "\n".join(_LPREFIX.sub("", l, count=1) for l in lines)
    return block


# -- matcher ---------------------------------------------------------------------

@dataclass
class MatchResult:
    tier: int  # 1 exact, 2 trailing-whitespace, 3 indentation, 0 = none
    count: int
    new_text: str | None = None
    start_line: int = 0  # 1-based first line of the replaced region in new text
    replace_line_count: int = 0
    candidates: list[int] = field(default_factory=list)  # 1-based lines (ambiguous matches)


def _block_lines(block: str) -> list[str]:
    lines = block.split("\n")
    while lines and lines[-1] == "":
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    return lines


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _common_indent(lines: list[str]) -> str:
    indents = [_leading_ws(l) for l in lines if l.strip()]
    if not indents:
        return ""
    prefix = os.path.commonprefix(indents)
    return prefix


def _reindent(replace_lines: list[str], baseline: str) -> list[str]:
    dedented = textwrap.dedent("\n".join(replace_lines)).split("\n")
    return [(baseline + l) if l.strip() else "" for l in dedented]


def _dedent_cmp(lines: list[str]) -> list[str]:
    return [l.rstrip() for l in textwrap.dedent("\n".join(lines)).split("\n")]


def find_and_replace(content: str, search_block: str, replace_block: str) -> MatchResult:
    """Apply the 3-tier matcher on \\n-normalized text. Uniqueness is checked at the first tier that matches."""
    # Tier 1: exact substring.
    count = content.count(search_block)
    if count == 1:
        idx = content.index(search_block)
        new_text = content[:idx] + replace_block + content[idx + len(search_block):]
        start = content[:idx].count("\n") + 1
        return MatchResult(1, 1, new_text, start, max(1, replace_block.count("\n") + 1))
    if count > 1:
        starts, pos = [], 0
        while (pos := content.find(search_block, pos)) != -1:
            starts.append(content[:pos].count("\n") + 1)
            pos += 1
        return MatchResult(1, count, candidates=starts)

    file_lines = content.split("\n")
    s_lines = _block_lines(search_block)
    r_lines = replace_block.split("\n")
    while r_lines and r_lines[-1] == "" and len(r_lines) > 1:
        r_lines.pop()
    if replace_block == "":
        r_lines = []
    if not s_lines:
        return MatchResult(0, 0)
    n = len(s_lines)

    def apply(i: int, new_lines: list[str], tier: int) -> MatchResult:
        out = file_lines[:i] + new_lines + file_lines[i + n:]
        return MatchResult(tier, 1, "\n".join(out), i + 1, max(1, len(new_lines)))

    # Tier 2: line-by-line ignoring trailing whitespace.
    target = [l.rstrip() for l in s_lines]
    hits = [i for i in range(len(file_lines) - n + 1) if [l.rstrip() for l in file_lines[i:i + n]] == target]
    if len(hits) == 1:
        return apply(hits[0], r_lines, 2)
    if len(hits) > 1:
        return MatchResult(2, len(hits), candidates=[h + 1 for h in hits])

    # Tier 3: indentation-flexible (dedented comparison), re-indent replacement.
    target3 = _dedent_cmp(s_lines)
    hits = [i for i in range(len(file_lines) - n + 1) if _dedent_cmp(file_lines[i:i + n]) == target3]
    if len(hits) == 1:
        i = hits[0]
        baseline = _common_indent(file_lines[i:i + n])
        return apply(i, _reindent(r_lines, baseline), 3)
    if len(hits) > 1:
        return MatchResult(3, len(hits), candidates=[h + 1 for h in hits])
    return MatchResult(0, 0)


def closest_lines(content: str, search_block: str, top: int = 3) -> list[tuple[int, float, str]]:
    lines = content.split("\n")
    probe = next((l.strip() for l in search_block.split("\n") if l.strip()), "")
    if not probe:
        return []
    scored = []
    for i, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        ratio = difflib.SequenceMatcher(None, probe, line.strip()).ratio()
        scored.append((i, ratio, line.strip()))
    scored.sort(key=lambda t: -t[1])
    return [s for s in scored[:top] if s[1] >= 0.4]


# -- toolbox -----------------------------------------------------------------------

class ToolBox:
    def __init__(
        self,
        config: Config,
        safety: Safety,
        undo: UndoManager,
        shell_runner: Callable[[str, int], tuple[int, str]] | None = None,
        aws: AwsCommands | None = None,
    ):
        self.config = config
        self.safety = safety
        self.undo = undo
        self.read_files_history: set[Path] = set()
        self.modification_count = 0
        self.aws = aws if aws is not None else AwsCommands()
        self.bad_commands = 0  # commands sent back this turn because part of them does not exist
        self.timed_out: tuple[str, int] | None = None  # (command, seconds) of a command that ran out of time this turn
        self._live_line: Callable[[str], None] | None = None
        self._shell_runner = shell_runner or (
            lambda cmd, timeout: run_command(cmd, timeout, self.root, on_line=self._live_line)
        )

    @property
    def root(self) -> Path:
        return self.config.workspace_root

    def _rel(self, p: Path) -> str:
        return rel_display(p, self.root)

    # dispatcher
    def execute(self, name: str, args: dict[str, Any]) -> str:
        handler = getattr(self, f"tool_{name}", None)
        if name not in TOOL_NAMES or handler is None:
            return f"ERROR: unknown tool '{name}'. Available: {', '.join(sorted(TOOL_NAMES))}."
        try:
            return handler(**args)
        except TypeError as exc:
            return f"ERROR: bad arguments for {name}: {exc}"
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # tool errors go back to the model, never crash the REPL
            return f"ERROR: {name} failed: {type(exc).__name__}: {exc}"

    # 1. list_files
    def tool_list_files(self, directory: str = ".", max_depth: int = 3) -> str:
        base = resolve_path(directory, self.root)
        if not base.exists():
            return f"ERROR: directory not found: {directory}"
        if base.is_file():
            return self._rel(base)
        max_depth = max(1, min(int(max_depth), 10))
        entries: list[str] = []
        total = 0
        for dirpath, dirnames, filenames in os.walk(base):
            cur = Path(dirpath)
            depth = len(cur.relative_to(base).parts)
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.endswith(".egg-info"))
            rel_dir = cur.relative_to(base).as_posix()
            prefix = "" if rel_dir == "." else rel_dir + "/"
            if depth + 1 >= max_depth:
                for d in dirnames:
                    total += 1
                    if len(entries) < LIST_MAX_ENTRIES:
                        entries.append(f"{prefix}{d}/ (...)")
                dirnames[:] = []
            else:
                for d in dirnames:
                    total += 1
                    if len(entries) < LIST_MAX_ENTRIES:
                        entries.append(f"{prefix}{d}/")
            for f in sorted(filenames):
                total += 1
                if len(entries) < LIST_MAX_ENTRIES:
                    entries.append(prefix + f)
        entries.sort(key=_listing_order)
        header = f"{self._rel(base)}/"
        if not entries:
            return header + "\n(empty)"
        out = header + "\n" + "\n".join(entries)
        if total > LIST_MAX_ENTRIES:
            out += f"\n... [truncated: showing {LIST_MAX_ENTRIES} of {total} entries; list a subfolder]"
        return out

    # 2. repo_outline
    def tool_repo_outline(self, path: str = ".") -> str:
        target = resolve_path(path, self.root)
        return get_repo_outline(target, max_tokens=400, workspace_root=self.root)

    # 3. search_code
    def tool_search_code(self, query: str, path: str = ".") -> str:
        if not str(query).strip():
            return "ERROR: query is empty."
        target = resolve_path(path, self.root)
        if not target.exists():
            return f"ERROR: path not found: {path}"
        rg = shutil.which("rg")
        if rg:
            result = self._search_rg(rg, query, target)
            if result is not None:
                return result
        return self._search_python(query, target)

    def _format_hit(self, file: Path, num: int, line: str) -> str:
        snippet = line.strip()
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        return f"{self._rel(file)}:{num}: {snippet}"

    def _search_rg(self, rg: str, query: str, target: Path) -> str | None:
        cmd = [rg, "-n", "-i", "--no-heading", "--color", "never", "--max-columns", "300"]
        for d in sorted(IGNORE_DIRS):
            cmd += ["-g", f"!{d}/"]
        try:
            re.compile(query)
        except re.error:
            cmd.append("-F")
        cmd += ["--", query, str(target)]
        try:
            proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode not in (0, 1):
            return None
        hits = []
        for raw in proc.stdout.splitlines():
            m = re.match(r"^(.*?):(\d+):(.*)$", raw) if not target.is_file() else re.match(r"^(\d+):(.*)$", raw)
            if not m:
                continue
            if target.is_file():
                hits.append(self._format_hit(target, int(m.group(1)), m.group(2)))
            else:
                hits.append(self._format_hit(Path(m.group(1)).resolve(), int(m.group(2)), m.group(3)))
            if len(hits) > SEARCH_MAX_MATCHES:
                break
        return self._format_search(hits, query)

    def _search_python(self, query: str, target: Path) -> str:
        try:
            pattern = re.compile(query, re.IGNORECASE)
            matcher = pattern.search
        except re.error:
            needle = query.lower()
            matcher = lambda s: needle in s.lower()  # noqa: E731
        hits: list[str] = []
        for f in iter_files(target):
            if is_binary(f):
                continue
            try:
                with f.open("r", encoding="utf-8", errors="replace") as fh:
                    for num, line in enumerate(fh, start=1):
                        if matcher(line):
                            hits.append(self._format_hit(f, num, line))
                            if len(hits) > SEARCH_MAX_MATCHES:
                                return self._format_search(hits, query)
            except OSError:
                continue
        return self._format_search(hits, query)

    def _format_search(self, hits: list[str], query: str) -> str:
        if not hits:
            return f"No matches for {query!r}."
        out = "\n".join(hits[:SEARCH_MAX_MATCHES])
        if len(hits) > SEARCH_MAX_MATCHES:
            out += f"\n... [more than {SEARCH_MAX_MATCHES} matches; narrow the query or path]"
        return out

    # 4. read_file
    def tool_read_file(self, path: str, start_line: int = 1, end_line: int = 160) -> str:
        target = resolve_path(path, self.root)
        if not target.exists():
            return not_found(self.root, path, "Use list_files or search_code to find it.")
        if target.is_dir():
            return f"ERROR: {path} is a directory. Use list_files."
        if is_binary(target):
            return f"ERROR: {path} looks like a binary file; not reading it."
        text, _ = read_text(target)
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        total = len(lines)
        self.read_files_history.add(target)
        if total == 0:
            return f"(file {self._rel(target)} is empty)\n--- Showing lines 0-0 of 0 ---"
        start = max(1, int(start_line))
        end = int(end_line) if end_line is not None else start + self.config.max_read_lines - 1
        if end < start:
            end = start
        end = min(end, start + self.config.max_read_lines - 1, total)
        if start > total:
            return f"ERROR: start_line {start} is past the end of the file ({total} lines)."
        body = numbered(lines[start - 1:end], start)
        footer = f"--- Showing lines {start}-{end} of {total} ---"
        if end < total:
            footer += f" (more: read_file start_line={end + 1})"
        return f"{body}\n{footer}"

    # 5. edit_file
    def tool_edit_file(self, path: str, search_block: str, replace_block: str) -> str:
        target = resolve_path(path, self.root)
        if not target.exists():
            return not_found(self.root, path, "Use create_file for new files.")
        if target not in self.read_files_history:
            return f"ERROR: you must call read_file on {path} before edit_file."
        if not search_block or not search_block.strip():
            return "ERROR: search_block is empty. Copy 3-15 exact lines from read_file output."
        if not self.safety.check_write_allowed(target):
            return f"ERROR: write to {target} outside the workspace was denied by the user."

        content, fmt = read_text(target)
        raw_search = search_block.replace("\r\n", "\n")
        search = raw_search
        replace = replace_block.replace("\r\n", "\n") if replace_block else ""
        if raw_search not in content:
            cleaned = strip_line_prefixes(raw_search)
            if cleaned != raw_search:  # model copied `L12: ` prefixes from read_file
                search = cleaned
                replace = strip_line_prefixes(replace)

        result = find_and_replace(content, search, replace)
        if result.count == 0:
            self.config.ephemeral_think = True
            msg = f"ERROR: search_block not found in {path} (tried exact, trailing-space and indentation-flexible matching)."
            near = closest_lines(content, search)
            if near:
                msg += "\nClosest lines: " + "; ".join(f"L{n}: {t[:60]}" for n, _, t in near)
            msg += "\nCall read_file on that region and copy the lines exactly."
            return msg
        if result.count > 1:
            where = ", ".join(f"L{c}" for c in result.candidates[:6])
            return (
                f"ERROR: search_block matches {result.count} places in {path} ({where}). "
                "Add 2-4 more surrounding lines so it matches exactly once."
            )
        new_text = result.new_text or ""
        if new_text == content:
            return "No change: replace_block is identical to the matched text."
        if not self.safety.approve_edit(target, content, new_text):
            return "Edit rejected by the user. Ask what they want instead, or try a different change."

        entry = self.undo.record_modified(target)
        try:
            write_text(target, new_text, fmt)
        except OSError as exc:
            self.undo.discard_last(entry)
            return f"ERROR: could not write {path}: {exc}"
        self.read_files_history.add(target)
        self.modification_count += 1

        new_lines = new_text.split("\n")
        s = max(1, result.start_line - 2)
        e = min(len(new_lines), s + SNIPPET_LINES - 1)
        snippet = numbered(new_lines[s - 1:e], s)
        tier = {1: "exact", 2: "trailing-whitespace", 3: "indentation-flexible"}[result.tier]
        return f"OK: edited {self._rel(target)} ({tier} match). Updated lines:\n{snippet}"

    # 6. create_file
    def tool_create_file(self, path: str, content: str) -> str:
        target = resolve_path(path, self.root)
        if target.exists() and target.is_dir():
            return f"ERROR: {path} is a directory."
        if not self.safety.check_write_allowed(target):
            return f"ERROR: write to {target} outside the workspace was denied by the user."
        content = content or ""
        existed = target.exists()
        old: str | None = None
        fmt = FileFormat()
        if existed:
            if is_binary(target):
                return f"ERROR: {path} is an existing binary file; refusing to overwrite."
            old, fmt = read_text(target)
            if old == content.replace("\r\n", "\n"):
                self.read_files_history.add(target)
                return f"No change: {path} already has this content."
        if not self.safety.approve_create(target, content, old):
            return "File write rejected by the user."
        entry = self.undo.record_modified(target) if existed else self.undo.record_created(target)
        try:
            write_text(target, content, fmt)
        except OSError as exc:
            self.undo.discard_last(entry)
            return f"ERROR: could not write {path}: {exc}"
        self.read_files_history.add(target)
        self.modification_count += 1
        n = content.count("\n") + (0 if content.endswith("\n") or not content else 1)
        verb = "overwrote" if existed else "created"
        return f"OK: {verb} {self._rel(target)} ({n} lines). You can edit_file it now."

    def run_shell_now(self, command: str, timeout: int) -> tuple[int, str]:
        """Without asking: the caller has the user's approval. A live line shows the time and the latest output."""
        view = ShellView(self.safety.console)
        self._live_line = view.set_line
        try:
            with live_view(view):
                return self._shell_runner(command, timeout)
        finally:
            self._live_line = None

    # 7. run_shell
    def tool_run_shell(self, command: str) -> str:
        command = (command or "").strip()
        if not command:
            return "ERROR: command is empty."
        problems = command_problems(command, self.aws)
        if problems:
            self.bad_commands += 1
            self.safety.console.print(Text(f"Sent back to the model, not run: {problems[0]}", style="yellow"))
            return ("ERROR: not run, because part of this command does not exist.\n" + "\n".join(problems)
                    + "\nFix the command and call run_shell again.")
        if not self.safety.approve_shell(command):
            return "Command rejected by the user. Do not retry it; ask or choose another approach."
        is_help = help_only(command, self.root)
        w = command_words(command)
        if is_help and w[:1] == ["aws"] and (answer := aws_help(self.aws, w)):
            return f"Exit code: 0\n{answer}"
        timeout = LONG_TIMEOUT if slow_command(command) else self.config.shell_timeout
        code, output = self.run_shell_now(command, timeout)
        if code != 0:
            self.config.ephemeral_think = True
        if is_help and len(output) > HELP_CHARS:
            output = output[:HELP_CHARS].rstrip() + "\n... (help cut here; ask for the help of one command)"
        output = truncate_output(output.rstrip()) if not is_help and output.strip() else (output.rstrip() or "(no output)")
        if code == 124 and TIMEOUT_MARK in output:
            self.timed_out = (command, timeout)
            output += (f"\n(picocoder: stopped after {duration(timeout)}; its work may be half done. "
                       "Do not run it again: the user will run it.)")
        return f"Exit code: {code}\n{output}"


_TOOL_WORD = re.compile(r"(^|[;|{(]\s*)([A-Za-z][\w-]*)(?=\s|$)")


def use_cmd_files(command: str) -> str:
    """`npm` as `npm.cmd`, and so on. PowerShell prefers npm.ps1, which Windows blocks unless scripts are allowed."""
    def fix(m: re.Match[str]) -> str:
        found = shutil.which(m[2] + ".cmd")
        return f"{m[1]}{m[2]}.cmd" if found and Path(found).with_suffix(".ps1").exists() else m[0]
    return _TOOL_WORD.sub(fix, command)


def _listing_order(entry: str) -> tuple[str, int, str]:
    """Top-level files first, then each folder followed by what is in it. Sorted as plain text,
    `how-to.md` came right after `frontend/` and a small model took it for a file in that folder."""
    path = entry.removesuffix(" (...)")
    folder, _, name = path.rstrip("/").rpartition("/")
    if path.endswith("/"):
        return (path, 0, "")
    return (folder + "/" if folder else "", 1, name.lower())


def same_name(root: Path, path: str, limit: int = 3) -> list[str]:
    """Files in the project with the file name of `path`, for a hint when a guessed path is wrong."""
    name = Path(str(path).replace("\\", "/")).name.lower()
    if not name:
        return []
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.endswith(".egg-info"))
        found += [(Path(dirpath) / f).relative_to(root).as_posix() for f in filenames if f.lower() == name]
        if len(found) > limit:
            break
    return found[:limit]


def not_found(root: Path, path: str, then: str) -> str:
    hits = same_name(root, path)
    if len(hits) == 1:
        return f"ERROR: file not found: {path}. Did you mean `{hits[0]}`? Use that path."
    if hits:
        return f"ERROR: file not found: {path}. Files with that name: {', '.join(f'`{h}`' for h in hits)}."
    return f"ERROR: file not found: {path}. {then}"


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def named_files(root: Path, text: str, limit: int = 3, max_files: int = 3000) -> list[str]:
    """Project files that a message names, also loosely: "the how to work with me" -> how-to-work-with-me.md.
    One-word names such as "plan" or "index" only count when written with their extension."""
    said, lower, found, seen = " " + " ".join(_words(text)) + " ", text.lower(), [], 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.startswith(".") and not d.endswith(".egg-info"))
        for f in sorted(filenames):
            seen += 1
            parts = _words(Path(f).stem)
            loose = len(parts) >= 2 and len("".join(parts)) >= 6 and f" {' '.join(parts)} " in said
            if loose or (len(f) > 4 and "." in f and re.search(rf"(?<![\w/\\-]){re.escape(f.lower())}(?![\w-])", lower)):
                found.append((Path(dirpath) / f).relative_to(root).as_posix())
        if len(found) >= limit or seen > max_files:
            break
    return found[:limit]


def powershell_chains(command: str) -> str:
    """`a && b` as `a; if ($?) { b }`: Windows PowerShell 5.1 does not know && and || (PowerShell 7 does).
    Each statement between `;` is rewritten on its own; text in quotes and in { } is left as it is."""
    if "&&" not in command and "||" not in command:
        return command
    return "; ".join(_chain(s) for s in _split_top(command, ";") if s.strip())


def _split_top(command: str, sep: str) -> list[str]:
    out, quote, depth, start = [], "", 0, 0
    for i, c in enumerate(command):
        if quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c in "{(":
            depth += 1
        elif c in "})":
            depth -= 1
        elif c == sep and depth == 0:
            out.append(command[start:i])
            start = i + 1
    return out + [command[start:]]


def _chain(command: str) -> str:
    parts, quote, depth, start = [], "", 0, 0
    i = 0
    while i < len(command):
        c = command[i]
        if quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c in "{(":
            depth += 1
        elif c in "})":
            depth -= 1
        elif depth == 0 and command.startswith(("&&", "||"), i):
            parts.append((command[start:i].strip(), command[i:i + 2]))
            start = i = i + 2
            continue
        i += 1
    if not parts:
        return command.strip()
    # Nested, because $? is true again after an `if` that was skipped: `a; if ($?) { b }; if ($?) { c }` ran c after a failed.
    text = command[start:].strip()
    for cmd, op in reversed(parts):
        text = f"{cmd}; if ({'$?' if op == '&&' else '-not $?'}) {{ {text} }}"
    return text


def shell_argv(command: str) -> list[str]:
    if sys.platform.startswith("win"):
        exe = shutil.which("powershell.exe") or shutil.which("pwsh.exe")
        if exe:
            prefix = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; "
            if Path(exe).name.lower() == "powershell.exe":
                command = powershell_chains(command)
            return [exe, "-NoProfile", "-NonInteractive", "-Command", prefix + use_cmd_files(command)]
        return ["cmd.exe", "/d", "/s", "/c", command]
    return ["/bin/sh", "-c", command]


def kill_tree(proc: subprocess.Popen) -> None:
    """Also what the shell started: npm would go on, and its open output would keep picocoder waiting."""
    if sys.platform.startswith("win"):
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
    proc.kill()


def duration(seconds_: int) -> str:
    if seconds_ % 60 == 0 and seconds_ >= 60:
        minutes = seconds_ // 60
        return f"{minutes} minute{'s' if minutes != 1 else ''}"
    return f"{seconds_} seconds"


def one_command(command: str) -> str:
    """The part of a command that matters for a message: the slow one, else the last that is not `cd`."""
    from picocoder.command_safety import statements
    parts = statements(command)
    slow = [p for p in parts if slow_command(p)]
    rest = [p for p in parts if not re.match(r"(?i)(cd|set-location|pushd)\b", p)]
    return (slow or rest or parts or [command])[0]


def powershell_form(command: str) -> str:
    """The command as typed in Windows PowerShell 5.1, which has no `&&` or `||`."""
    return re.sub(r"\s*(?:&&|\|\|)\s*", "; ", command.strip())


def run_command(
    command: str, timeout: int = 60, cwd: Path | None = None, on_line: Callable[[str], None] | None = None,
) -> tuple[int, str]:
    """Run a shell command, returning (exit_code, combined stdout+stderr). Ctrl+C kills the child.

    The output is read while it arrives, so `on_line` gets each latest line (npm redraws its progress
    with carriage returns, which count as line ends here)."""
    try:
        proc = subprocess.Popen(
            shell_argv(command),
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    except OSError as exc:
        return 127, f"Could not start shell: {exc}"
    parts: list[str] = []

    def read() -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        stream = proc.stdout
        while stream is not None:
            try:
                chunk = stream.read1(4096) if hasattr(stream, "read1") else stream.read(4096)
            except (OSError, ValueError):
                break
            if not chunk:
                break
            text = decoder.decode(chunk)
            parts.append(text)
            if on_line is not None:
                pending += text
                pieces = re.split(r"[\r\n]", pending)
                pending = pieces.pop()
                for piece in reversed(pieces):
                    line = _ANSI_CODES.sub("", piece).strip()
                    if line:
                        on_line(line)
                        break
                if len(pending) > 4000:
                    pending = pending[-2000:]
        parts.append(decoder.decode(b"", final=True))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()

    def output() -> str:
        reader.join(timeout=5)  # something the command started may still hold the pipe open
        return "".join(parts).replace("\r\n", "\n").replace("\r", "\n")

    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                proc.wait(timeout=0.2)
                return proc.returncode, output()
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    kill_tree(proc)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                    return 124, output() + f"\n{TIMEOUT_MARK} {timeout}s and was killed]"
    except KeyboardInterrupt:
        kill_tree(proc)
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        raise


def tool_result_summary(name: str, args: dict[str, Any]) -> str:
    """Short one-line label for UI output."""
    key = next((k for k in ("path", "directory", "command", "query") if k in args), None)
    val = str(args[key]) if key else ""
    if len(val) > 60:
        val = val[:57] + "..."
    return f"{name}({json.dumps(val) if key else ''})"
