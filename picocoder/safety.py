"""Workspace sandbox, diff previews, confirmation prompts and the multi-step undo stack."""

from __future__ import annotations

import difflib
import itertools
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from picocoder.config import Config

AskFn = Callable[[str], str]

PREVIEW_MAX_CHARS = 6000


def resolve_path(path_str: str | Path, workspace_root: Path) -> Path:
    """Resolve an LLM-supplied path (forward or back slashes, relative or absolute)."""
    text = str(path_str).strip().strip('"').strip("'")
    if not text:
        text = "."
    p = Path(text).expanduser()
    if not p.is_absolute():
        p = workspace_root / p
    return p.resolve()


def is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def rel_display(path: Path, root: Path) -> str:
    """Forward-slash path relative to root, or absolute if outside."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix() or "."
    except ValueError:
        return path.as_posix()


def make_diff(old: str, new: str, label: str) -> str:
    diff = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"a/{label}",
        tofile=f"b/{label}",
        n=3,
    )
    lines = []
    for line in diff:
        lines.append(line if line.endswith("\n") else line + "\n")
    return "".join(lines)


def colorize_diff(diff_text: str) -> Text:
    out = Text()
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---")):
            style = "bold"
        elif line.startswith("@@"):
            style = "cyan"
        elif line.startswith("+"):
            style = "green"
        elif line.startswith("-"):
            style = "red"
        else:
            style = ""
        out.append(line + "\n", style=style)
    return out


def _console_ask(console: Console) -> AskFn:
    def ask(question: str) -> str:
        try:
            return console.input(question, markup=False)  # keep [y]es and file names in [brackets]
        except EOFError:
            # stdin closed (e.g. pipe mode without a console): treat as "no".
            console.print("[dim](no console input available: answering No)[/dim]")
            return ""

    return ask


class Safety:
    """All user confirmations go through `ask`, which tests replace with a stub."""

    def __init__(self, config: Config, console: Console | None = None, ask: AskFn | None = None):
        self.config = config
        self.console = console or Console()
        self.ask: AskFn = ask or _console_ask(self.console)

    # -- generic prompts -------------------------------------------------
    def confirm_yes_no(self, question: str, default: bool = False) -> bool:
        answer = (self.ask(question) or "").strip().lower()
        if not answer:
            return default
        return answer in {"y", "yes"}

    # -- sandbox ----------------------------------------------------------
    def check_write_allowed(self, path: Path) -> bool:
        """Inside the workspace: allowed. Outside: an elevated y/N prompt, never bypassed by /auto."""
        if is_inside(path, self.config.workspace_root):
            return True
        self.console.print(
            Panel(
                Text(f"Target is OUTSIDE the workspace:\n{path}", style="bold red"),
                title="OUTSIDE WORKSPACE WARNING",
                border_style="red",
            )
        )
        return self.confirm_yes_no(f"[OUTSIDE WORKSPACE WARNING: Allow write to {path}? y/N] ")

    # -- edit / create approval --------------------------------------------
    def _approve_with_always(self, question: str) -> bool:
        answer = (self.ask(question) or "").strip().lower()
        if answer in {"a", "always"}:
            self.config.auto_approve_edits = True
            self.console.print("[yellow]Auto-approve edits enabled for this session (shell still asks).[/yellow]")
            return True
        return answer in {"y", "yes"}

    def approve_edit(self, path: Path, old: str, new: str) -> bool:
        label = rel_display(path, self.config.workspace_root)
        diff_text = make_diff(old, new, label)
        if len(diff_text) > PREVIEW_MAX_CHARS:
            diff_text = diff_text[:PREVIEW_MAX_CHARS] + "\n... [diff preview truncated]\n"
        self.console.print(Panel(colorize_diff(diff_text), title=f"edit_file: {label}", border_style="yellow"))
        if self.config.auto_approve_edits:
            self.console.print("[dim]auto-approved (auto-edit ON)[/dim]")
            return True
        return self._approve_with_always("Apply this edit? [y]es / [n]o / [a]lways: ")

    def approve_create(self, path: Path, content: str, old: str | None) -> bool:
        label = rel_display(path, self.config.workspace_root)
        if old is not None:
            diff_text = make_diff(old, content, label)
            if len(diff_text) > PREVIEW_MAX_CHARS:
                diff_text = diff_text[:PREVIEW_MAX_CHARS] + "\n... [diff preview truncated]\n"
            body = colorize_diff(diff_text)
            title = f"create_file (OVERWRITE): {label}"
        else:
            preview = content if len(content) <= PREVIEW_MAX_CHARS else content[:PREVIEW_MAX_CHARS] + "\n... [preview truncated]"
            lexer = Syntax.guess_lexer(label, code=preview)
            body = Syntax(preview, lexer, line_numbers=True, word_wrap=True)
            title = f"create_file: {label}"
        self.console.print(Panel(body, title=title, border_style="yellow"))
        if self.config.auto_approve_edits:
            self.console.print("[dim]auto-approved (auto-edit ON)[/dim]")
            return True
        return self._approve_with_always("Write this file? [y]es / [n]o / [a]lways: ")

    def approve_shell(self, command: str) -> bool:
        self.console.print(
            Panel(Text(command, style="bold"), title="run_shell: command to execute", border_style="red")
        )
        if self.config.auto_approve_shell:
            self.console.print("[red dim]auto-approved (Auto ALL)[/red dim]")
            return True
        if self.config.auto_safe_shell:
            from picocoder.command_safety import risk  # here, because command_safety imports this module

            why = risk(command, self.config.workspace_root)
            if not why:
                self.console.print("[dim]auto-approved (Auto ON: safe command)[/dim]")
                return True
            self.console.print(Text(f"Auto ON asks, because {why}.", style="yellow"))
        return self.confirm_yes_no("Run this command? [y/N]: ")


# -- undo -------------------------------------------------------------------

@dataclass
class UndoEntry:
    kind: str  # "modified" | "created"
    path: Path
    original: bytes | None = None
    backup_path: Path | None = None


class UndoManager:
    """Ordered undo stack (in memory) plus on-disk backups under .picocoder/backups/."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root
        self.state_dir = workspace_root / ".picocoder"
        self.backup_dir = self.state_dir / "backups"
        self.stack: list[UndoEntry] = []
        self.last_undone: Path | None = None
        self._counter = itertools.count(1)
        self._session = time.strftime("%Y%m%d-%H%M%S")

    def ensure_dirs(self) -> None:
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        ignore = self.state_dir / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")

    def record_modified(self, path: Path) -> UndoEntry:
        original = path.read_bytes()
        backup_path: Path | None = None
        try:
            self.ensure_dirs()
            backup_path = self.backup_dir / f"{self._session}_{next(self._counter):03d}_{path.name}.bak"
            backup_path.write_bytes(original)
        except OSError:
            backup_path = None  # in-memory snapshot still allows undo
        entry = UndoEntry("modified", path, original, backup_path)
        self.stack.append(entry)
        return entry

    def record_created(self, path: Path) -> UndoEntry:
        entry = UndoEntry("created", path)
        self.stack.append(entry)
        return entry

    def discard_last(self, entry: UndoEntry) -> None:
        """Drop an entry whose write failed."""
        if self.stack and self.stack[-1] is entry:
            self.stack.pop()

    def __len__(self) -> int:
        return len(self.stack)

    def undo(self) -> str:
        """Undo the most recent action. Returns a human-readable message."""
        if not self.stack:
            return "Nothing to undo."
        entry = self.stack.pop()
        self.last_undone = entry.path
        label = rel_display(entry.path, self.workspace_root)
        if entry.kind == "created":
            if entry.path.exists():
                try:
                    entry.path.unlink()
                except OSError as exc:
                    self.stack.append(entry)
                    return f"Could not delete {label}: {exc}"
                return f"Undo: deleted newly created file {label}."
            return f"Undo: {label} was already gone (created file)."
        data = entry.original
        if data is None and entry.backup_path and entry.backup_path.exists():
            data = entry.backup_path.read_bytes()
        if data is None:
            return f"Undo failed: no snapshot for {label}."
        try:
            entry.path.parent.mkdir(parents=True, exist_ok=True)
            entry.path.write_bytes(data)
        except OSError as exc:
            self.stack.append(entry)
            return f"Could not restore {label}: {exc}"
        return f"Undo: restored {label} ({len(data)} bytes)."
