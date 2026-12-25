"""Suggestions while typing a slash command at the main prompt."""

from __future__ import annotations

import re
from typing import Iterable

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document


class SlashCompleter(Completer):
    """Offers the commands that start with what is typed. Plain messages never get suggestions."""

    def __init__(self, rows: Iterable[tuple[str, str]]):
        # a row such as ("/exit, /quit", "Exit") names two commands
        self.commands = [(m.group(0), name, desc) for name, desc in rows for m in re.finditer(r"/[a-z]+", name)]

    def get_completions(self, document: Document, complete_event: CompleteEvent) -> Iterable[Completion]:
        typed = document.text_before_cursor.lower()
        if not re.fullmatch(r"/[a-z]*", typed) or document.text_after_cursor.strip():
            return
        for command, name, desc in self.commands:
            if command.startswith(typed):
                shown = command if "," in name else name
                yield Completion(command, start_position=-len(typed), display=shown, display_meta=desc)
