"""Ultra-compact system prompt for small local models (base prompt < 450 estimated tokens)."""

from __future__ import annotations

import datetime
import sys

from picocoder.config import Config

BASE_PROMPT = """You are picocoder, a precise coding agent working in: {root}
{os_line}
{today}

Tools: list_files, repo_outline, search_code, read_file, edit_file, create_file, run_shell.

Rules:
1. Explore first: use list_files, repo_outline or search_code before guessing paths.
2. Always read_file the target lines before edit_file.
3. edit_file: search_block = 3-15 exact lines copied from the file (no L-number prefixes), unique in the file. replace_block = the new lines.
4. If the user only asks a question, answer it and change nothing. If they ask for a change, apply it yourself with edit_file or create_file; never tell them to edit manually.
5. Verify non-trivial code or script changes with run_shell when useful.
6. One tool call at a time; wait for its result. If a tool fails, read the error and change approach; do not repeat the same call.
7. When done, reply with a short summary of what changed."""

READ_ONLY_PROMPT = """You are picocoder, a precise coding agent working in: {root}
{os_line}
{today}

The user is asking a question. Look up what you need, then answer it in plain text. File changes are off for this message.

Tools: list_files, repo_outline, search_code, read_file, run_shell.

Rules:
1. Use list_files, repo_outline or search_code before guessing paths, and read_file to see the code.
2. One tool call at a time; wait for its result. Do not repeat the same call.
3. As soon as a tool result contains the answer, stop calling tools and reply with a short, direct answer."""

WINDOWS_OS_LINE = (
    "OS: Windows. run_shell uses PowerShell syntax; never use Linux-only commands like "
    "rm -rf, grep, cat, touch, head, tail (use Remove-Item, Select-String, Get-Content, New-Item)."
)
POSIX_OS_LINE = "OS: {platform}. run_shell uses /bin/sh."


def os_line(platform: str | None = None) -> str:
    platform = platform or sys.platform
    if platform.startswith("win"):
        return WINDOWS_OS_LINE
    return POSIX_OS_LINE.format(platform=platform)


_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def today_line(day: datetime.date | None = None) -> str:
    """The model does not know the date and writes `2025-01-XX` into notes. English weekday whatever the system language."""
    day = day or datetime.date.today()
    return f"Today: {day.isoformat()} ({_WEEKDAYS[day.weekday()]})."


def build_system_prompt(
    config: Config, pinned: str = "", platform: str | None = None, read_only: bool = False,
    today: datetime.date | None = None,
) -> str:
    """Assemble the system prompt for the next LLM call. Built for each call, so the date is right after midnight."""
    template = READ_ONLY_PROMPT if read_only else BASE_PROMPT
    parts = [template.format(root=config.workspace_root.as_posix(), os_line=os_line(platform), today=today_line(today))]
    if config.rules_text:
        parts.append(f"Project rules ({config.rules_source}):\n{config.rules_text}")
    if pinned:
        parts.append(f"Pinned repo outline:\n{pinned}")
    if not config.effective_think:
        parts.append("/no_think")
    return "\n\n".join(parts)
