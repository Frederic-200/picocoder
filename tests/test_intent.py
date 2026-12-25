"""Question-only messages must never change files."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from rich.console import Console

from picocoder.config import Config
from picocoder.intent import forbids_files, is_question_only
from picocoder.llm import ChatResult
from picocoder.main import App

from test_llm_parsing import FakeClient, _call


@pytest.mark.parametrize("text", [
    "What port number does app.py use?",
    "what port does app.py use",
    "Which file defines load_config?",
    "What does the add function do?",
    "How do I fix this error?",
    "Why does the build fail?",
    "Explain how calc.py works.",
    "Is it safe to delete this file?",
    "Can you explain the update function?",
    "app.py uses which port?",
    "Hi! What does main.py do?",
])
def test_questions_are_read_only(text):
    assert is_question_only(text) is True


@pytest.mark.parametrize("text", [
    "The add function in calc.py subtracts instead of adding. Fix it.",
    "Create a file greet.py with a function greet(name).",
    "Can you fix the add function?",
    "Could you please rename foo to bar?",
    "Why does add fail? Fix it.",
    "Find out why the test fails and fix it",
    "What is wrong here, then correct it",
    "Why don't you add a docstring?",
    "I want you to add logging",
    "fix this",
    "yes",
    "do it",
    "go ahead",
    "The port should be 9000",
    "Analyze this input and fix the problem it shows.",
    "",
])
def test_change_requests_keep_edit_tools(text):
    assert is_question_only(text) is False


def make_app(tmp_path: Path, results: list[ChatResult], **cfg):
    (tmp_path / "app.py").write_text("PORT = 8123\n", encoding="utf-8")
    fake = FakeClient(results)
    out = io.StringIO()
    questions: list[str] = []
    app = App(
        Config(workspace_root=tmp_path.resolve(), **cfg), fake, Console(file=out, width=120),
        ask=lambda q: questions.append(q) or "y",
    )
    return app, fake, out, questions


EDIT = dict(path="app.py", search_block="PORT = 8123", replace_block="PORT = 1")


def tool_names(tools):
    return {t["function"]["name"] for t in tools}


def test_edit_is_blocked_on_a_question_even_with_auto_edit(tmp_path: Path):
    app, fake, out, questions = make_app(tmp_path, [
        ChatResult(tool_calls=[_call("read_file", path="app.py")]),
        ChatResult(tool_calls=[_call("edit_file", **EDIT)]),
        ChatResult(tool_calls=[_call("create_file", path="new.py", content="x")]),
        ChatResult(content="It uses port 8123."),
    ], auto_approve_edits=True)
    app.run_turn("What port does app.py use?")
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "PORT = 8123\n"
    assert not (tmp_path / "new.py").exists()
    assert questions == [] and len(app.undo) == 0
    blocked = [m["content"] for m in app.messages if m["role"] == "tool"][1:]
    assert all("file edits are off" in b for b in blocked) and len(blocked) == 2
    assert "/edit" in out.getvalue()
    assert tool_names(fake.tools[0]) == {"list_files", "repo_outline", "search_code", "read_file", "run_shell"}
    prompt = fake.calls[0][0]["content"]
    assert "edit_file" not in prompt and "create_file" not in prompt


def test_next_change_request_can_edit_again(tmp_path: Path):
    app, fake, _, _ = make_app(tmp_path, [
        ChatResult(tool_calls=[_call("read_file", path="app.py")]),
        ChatResult(content="8123"),
        ChatResult(tool_calls=[_call("edit_file", **EDIT)]),
        ChatResult(content="Done."),
    ])
    app.run_turn("What port does app.py use?")
    app.run_turn("Change it to 1")
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "PORT = 1\n"
    assert "edit_file" in tool_names(fake.tools[2])
    assert "edit_file" in fake.calls[2][0]["content"]


def test_edit_command_overrides_the_guard(tmp_path: Path):
    app, fake, out, _ = make_app(tmp_path, [
        ChatResult(tool_calls=[_call("read_file", path="app.py")]),
        ChatResult(tool_calls=[_call("edit_file", **EDIT)]),
        ChatResult(content="Done."),
    ])
    assert app.handle_command("/edit how about port 1?") is True
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "PORT = 1\n"
    assert app.handle_command("/edit") is True
    assert "Usage: /edit" in out.getvalue() and len(fake.calls) == 3


def test_piped_text_does_not_decide_the_intent(tmp_path: Path):
    app, fake, _, _ = make_app(tmp_path, [ChatResult(content="ok"), ChatResult(content="ok")])
    app.run_turn("why does this fail?\n\nPiped input:\nfix the config", intent="why does this fail?")
    app.run_turn("fix this\n\nPiped input:\nwhat happened?", intent="fix this")
    assert "edit_file" not in tool_names(fake.tools[0])
    assert "edit_file" in tool_names(fake.tools[1])


@pytest.mark.parametrize("text", [
    "make a hand over prompt from this analyzation. dont create any file. the prompt's purpose is just so that the next agent knows",
    "don't create any files", "do not write a file for this", "summarize it, no files", "never make new files",
    "write the handover without a file", "just give me the text", "answer only in the chat", "put it here in the chat",
    "no need to save anything", "Don't make any new file, just reply",
])
def test_messages_that_forbid_files(text):
    assert forbids_files(text)


@pytest.mark.parametrize("text", [
    "create a file named x.py", "make a new file for the login page", "fix the files in src", "write tests",
    "update the profile so no one can upload files", "don't forget to save", "list the files", "make a handover",
])
def test_ordinary_requests_do_not_forbid_files(text):
    assert not forbids_files(text)
