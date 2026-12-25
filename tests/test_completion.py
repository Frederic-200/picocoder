"""Slash-command suggestions: which commands are offered, and Tab in a (simulated) terminal."""

from __future__ import annotations

import threading
import time

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from picocoder.completion import SlashCompleter
from picocoder.main import HELP_ROWS
from picocoder.skills import SKILLS


def offered(text: str, cursor: int | None = None) -> list[str]:
    return [c.text for c in SlashCompleter(HELP_ROWS).get_completions(Document(text, cursor), CompleteEvent())]


def test_slash_alone_offers_every_command():
    names = offered("/")
    assert {"/help", "/model", "/plan", "/exit", "/quit"} <= set(names) and len(names) == len(set(names))
    assert {s.command for s in SKILLS} <= set(names)


def test_typing_narrows_the_list_in_any_case():
    assert offered("/co") == ["/compress", "/context"] and offered("/PL") == ["/plan"] and offered("/q") == ["/quit"]


@pytest.mark.parametrize("text", ["", "fix /pl", "/plan ", "/plan a gallery", "/zzz", "//", "src/app", "a / b"])
def test_nothing_is_offered_elsewhere(text):
    assert offered(text) == []


def test_nothing_is_offered_in_front_of_other_text():
    assert offered("/p the gallery", 2) == []


def type_keys(*parts: str) -> str:
    """What the prompt returns when `parts` are typed with a short pause between them."""
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        session = PromptSession(completer=SlashCompleter(HELP_ROWS), complete_while_typing=True)

        def send():
            for part in parts:
                time.sleep(0.3)
                keys.send_text(part)

        typist = threading.Thread(target=send)
        typist.start()
        try:
            return session.prompt("> ")
        finally:
            typist.join()


def test_tab_completes_the_command():
    assert type_keys("/pl", "\t", " a gallery", "\r") == "/plan a gallery"


def test_enter_without_tab_sends_what_was_typed():
    assert type_keys("/clear", "\r") == "/clear" and type_keys("/c", "\r") == "/c"
