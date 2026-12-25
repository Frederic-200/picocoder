"""Terminal layout: labelled sections, the live view with its timer, and the closing line of a turn."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

from rich.console import Console, ConsoleOptions, Group, RenderResult
from rich.live import Live
from rich.markdown import Markdown
from rich.rule import Rule
from rich.segment import Segment
from rich.text import Text

THINK_TAIL_LINES = 12
LIVE_MARGIN = 6  # lines kept free for the labels and the timer

_STYLES = {"You": "bold green", "Thinking": "dim", "Steps": "cyan", "Response": "bold blue"}


def section(console: Console, name: str, detail: str = "") -> None:
    """Print a labelled line that separates the parts of a conversation."""
    style = _STYLES.get(name, "bold magenta")
    title = Text(f"{name} · {detail}" if detail else name, style=style)
    console.print(Rule(title, align="center", style=style.replace("bold ", "")))


class Tail:
    """The last lines of a renderable, so a long live reply never scrolls the screen."""

    def __init__(self, renderable: Any, max_lines: int):
        self.renderable = renderable
        self.max_lines = max(1, max_lines)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        lines = console.render_lines(self.renderable, options.update(height=None), pad=False)
        for line in lines[-self.max_lines:]:
            yield from line
            yield Segment.line()


def looks_like_tool_request(text: str) -> bool:
    return text.lstrip().startswith(("{", "```json", "<tool_call>"))


class StreamView:
    """Live renderable for one model reply."""

    def __init__(self, console: Console, label: str = "waiting for the model") -> None:
        self.console = console
        self.label = label
        self.thinking = ""
        self.content = ""
        self.note = ""
        self.started = time.monotonic()
        self.first_content: float | None = None
        self.closed = False
        self.order: list[list[Any]] = []  # [kind, characters] in the order they arrived, for the raw record

    def on_event(self, kind: str, text: str) -> None:
        if self.order and self.order[-1][0] == kind:
            self.order[-1][1] += len(text)
        else:
            self.order.append([kind, len(text)])
        if kind == "retry":
            self.note = "Ollama timed out, trying once more"
        elif kind == "think":
            self.thinking += text
        else:
            if self.first_content is None and text.strip():
                self.first_content = time.monotonic()
            self.content += text

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        if self.closed:
            # Rich prints the final frame in full and cannot erase what scrolled away, so end empty.
            return
        thinking, content = self.thinking.strip(), self.content.strip()
        parts: list[Any] = []
        label = self.label
        if content:
            if looks_like_tool_request(content):
                label = f"preparing a tool request ({len(content):,} characters)"
            else:
                label = "writing"
                parts.append(Tail(Markdown(content), console.size.height - LIVE_MARGIN))
        elif thinking:
            label = "thinking"
            parts.append(Tail(Text(thinking, style="dim italic"), min(THINK_TAIL_LINES, console.size.height - LIVE_MARGIN)))
        if self.note:
            label = f"{self.note}; {label}"
        parts.append(Text(f"{label} ... {time.monotonic() - self.started:.0f}s", style="dim"))
        yield Group(*parts)


class ShellView:
    """Live line while a command runs: the time so far and the command's latest output line."""

    def __init__(self, console: Console, label: str = "running") -> None:
        self.console = console
        self.label = label
        self.line = ""
        self.started = time.monotonic()
        self.closed = False

    def set_line(self, line: str) -> None:
        self.line = line

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        if self.closed:
            return
        text = f"{self.label} · {seconds(time.monotonic() - self.started)}" + (f" · {self.line}" if self.line else "")
        yield Text(text, style="dim", no_wrap=True, overflow="ellipsis")


@contextmanager
def live_view(view: Any) -> Iterator[Any]:
    """Show `view` while the block runs, then remove it without leaving anything behind."""
    with Live(view, console=view.console, refresh_per_second=8, transient=True):
        try:
            yield view
        finally:
            view.closed = True


def thinking_tail(text: str) -> tuple[str, str]:
    """(detail for the label, last lines) of a finished thinking block."""
    lines = text.strip().splitlines()
    shown = lines[-THINK_TAIL_LINES:]
    detail = f"last {len(shown)} of {len(lines)} lines" if len(lines) > len(shown) else ""
    return detail, "\n".join(shown)


def seconds(value: float) -> str:
    if value < 60:
        return f"{value:.1f}s"
    minutes, rest = divmod(int(round(value)), 60)
    return f"{minutes}m {rest:02d}s"


class TurnClock:
    """Time spent on one turn, without the time spent waiting for the user's own answers."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.waited = 0.0
        self.answer_at: float | None = None

    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.started - self.waited)

    def mark_answer(self, moment: float | None) -> None:
        """`moment` is when the first text of the final answer arrived."""
        end = time.monotonic() if moment is None else moment
        self.answer_at = max(0.0, end - self.started - self.waited)


def closing_line(
    console: Console, clock: TurnClock, files: list[str], shell_ran: bool, edits_possible: bool = True
) -> None:
    parts = []
    if clock.answer_at is not None:
        parts.append(f"answer began {seconds(clock.answer_at)}")
    parts.append(f"total {seconds(clock.elapsed())}")
    if files:
        parts.append("Files changed: " + ", ".join(files))
    elif edits_possible:
        parts.append("No files changed")
    if shell_ran:
        parts.append("a shell command also ran")
    console.print(Rule(Text(" · ".join(parts), style="green" if files else "dim"), style="dim"))
