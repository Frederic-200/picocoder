"""Interview skill: trigger wording, answers, AGENTS.md and the full flow with a scripted model."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from rich.console import Console

from picocoder.config import Config
from picocoder.context_manager import check_pairing
from picocoder.llm import OllamaError
from picocoder.main import App
from picocoder.skills import find_skill
from picocoder.skills.interview import (
    END_MARK, FALLBACK_TOPICS, START_MARK, Question, clean_question, clean_topics, may_need_follow_up, merge_section, read_answer, same_topic, statements, Notes,
)

ORIGINAL_PROMPT = """I want to build a simple project. An angular project with
simple login and simple upload image and view image, much like a gallery library per account. I have put a How to work
with me file, you may read it and and make an agents.md so that every agents know where to get started. Next we'll get
started with grinding me / questioning me / interview me how we'll implement this project."""


@pytest.mark.parametrize("text", [
    ORIGINAL_PROMPT, "Interview me about a todo app", "Can you grill me on this idea?", "please question me first",
    "Don't start coding, interview me", "Do not write code until you interview me", "ask me some questions before we build",
])
def test_trigger(text):
    assert find_skill(text).name == "interview"


@pytest.mark.parametrize("text", [
    "Don't interview me, just fix it", "Why did you interview me?", "Add an 'interview me' button", "Add an interview page",
    "build a quiz app", "answer my question", "fix this without questioning me", "",
])
def test_no_trigger(text):
    assert find_skill(text) is None


Q = Question("Where?", [("Firebase", "you want it easy"), ("Own API", "you want control")])


@pytest.mark.parametrize("reply, expected", [
    ("1", ("decided", "Firebase")), ("2, but keep it simple", ("decided", "Own API (but keep it simple)")),
    ("2 but small", ("decided", "Own API (but small)")), ("3 users at most", ("decided", "3 users at most")),
    ("Supabase", ("decided", "Supabase")), ("any modern browser", ("decided", "any modern browser")),
    ("I'm not sure, you pick", ("open", "Firebase")), ("/skip", ("open", "Firebase")),
    ("not sure, maybe Supabase", ("decided", "not sure, maybe Supabase")),
])
def test_read_answer(reply, expected):
    assert read_answer(Q, reply) == expected


def test_bad_answers_ask_again():
    assert read_answer(Q, "7")[0] == "again" and read_answer(Q, "/model x")[0] == "again"


def test_model_output_is_checked():
    assert clean_topics(None) == FALLBACK_TOPICS and clean_topics({"topics": ["a", "A", "a."]}) == FALLBACK_TOPICS
    assert clean_topics({"topics": ["login", "storage", "Login", "design"]}) == ["login", "storage", "design"]
    assert clean_topics({"topics": ["where the agent file lives"]}, minimum=0) == []


def option(choice, reason="X", tradeoff="costs Y", key="user_wants"):
    return {"choice": choice, key: reason, "tradeoff": tradeoff}


def test_options_use_the_how_to_work_with_me_labels():
    data = {"question": "Which?", "recommended": option("A", "a fast start."),
            "good": option("B", "", ""), "best": option("C", "full control", key="user_prefers")}
    assert clean_question(data, set()).options == [
        ("A", "(Recommended if you want a fast start) Trade-off: costs Y."),
        ("B", "(Good choice)"),
        ("C", "(Best if you prefer full control) Trade-off: costs Y."),
    ]
    assert clean_question(data, {"which?"}) is None
    assert clean_question({"question": "Q", "recommended": option("A"), "good": option("a")}, set()) is None
    assert clean_question({"question": "Q", "recommended": "junk"}, set()) is None and clean_question(None, set()) is None


@pytest.mark.parametrize("reply, expected", [
    ("1", False), ("25MB", False), ("10 MB", False), ("2, but keep it simple", False), ("use aws cognito", True),
    ("users can share albums", True), ("1, and people can also pay for extra storage", True),
])
def test_only_the_users_own_words_can_raise_a_follow_up(reply, expected):
    assert may_need_follow_up(Q, reply) is expected


def test_answers_are_split_into_statements():
    notes = Notes("p", [("storage", "Firebase Storage, and Firebase Auth for login"), ("host", "Cloud (e.g., AWS S3); EU"), ("x", "3")])
    assert statements(notes) == ["Firebase Storage", "Firebase Auth for login", "Cloud (e.g., AWS S3)"]


@pytest.mark.parametrize("reason, shown", [
    ("Recommended if you want to share albums", "to share albums"), ("user wants speed", "speed"),
    ("Fast access", "fast access"), ("AWS tools", "AWS tools"),
    ("Cross-platform use", "cross-platform use"),
    ("the best quality", "the best quality"), ("user-friendly screens", "user-friendly screens"),
])
def test_repeated_labels_are_removed(reason, shown):
    data = {"question": "Q", "recommended": option("A", reason, ""), "good": option("B")}
    assert clean_question(data, set()).options[0][1] == f"(Recommended if you want {shown})"


def test_same_topic():
    assert same_topic("who can access the gallery", "Who will access the gallery?")
    assert not same_topic("who can delete albums", "who can access the gallery")


def test_merge_keeps_everything_else():
    first = merge_section(None, f"{START_MARK}\nold\n{END_MARK}\n")
    edited = first.replace("# Guide for agents", "# My title") + "\nMy own notes\n"
    merged = merge_section(edited, f"{START_MARK}\nnew\n{END_MARK}\n")
    assert "old" not in merged and "new" in merged and "# My title" in merged and merged.endswith("\nMy own notes\n")
    assert merge_section("Mine", f"{START_MARK}\nx\n{END_MARK}\n").startswith("Mine\n\n" + START_MARK)


class ModelStub:
    """Answers chat_json from the schema it is given."""

    def __init__(self, models=("qwen3.5:4b", "qwen3:4b"), fail_at=None, bad_questions=False, follow_up="", settled=None):
        self.models, self.fail_at, self.bad_questions = list(models), fail_at, bad_questions
        self.next_decision, self.settled = follow_up, settled or {}
        self.used, self.unloaded, self.prompts = [], [], []
        self.think_supported = None

    def list_models(self):
        return self.models

    def processor(self, model):
        return ""

    def unload(self, model):
        self.unloaded.append(model)

    def chat(self, *args):
        raise AssertionError("the interview must not use the normal chat with tools")

    def chat_json(self, model, messages, schema, max_tokens=500, temperature=0.2):
        self.used.append(model)
        self.prompts.append(messages[-1]["content"])
        if self.fail_at == len(self.used):
            raise OllamaError("Ollama timed out")
        props = schema["properties"]
        if "topics" in props:
            return {"project": "A photo gallery.", "topics": ["login", "storage", "limits"]}
        if "rules" in props:
            return {"rules": [f"Rule {i}" for i in range(8)]}
        if "next_decision" in props:
            return {"next_decision": self.next_decision}
        if "words" in props:
            return {"words": next((q for t, q in self.settled.items() if f"Topic: {t}" in messages[-1]["content"]), "")}
        if self.bad_questions:
            return None
        return {"question": f"Question {len(self.used)}?", "recommended": option("Firebase"),
                "good": option("Own API"), "best": option("Supabase", key="user_prefers")}


def interview(root: Path, answers, stub=None, text=ORIGINAL_PROMPT, interactive=True, **cfg):
    out = io.StringIO()
    replies, asked = list(answers), []

    def ask(question):
        asked.append(question)
        reply = replies.pop(0) if replies else ""
        if reply is KeyboardInterrupt:
            raise KeyboardInterrupt
        return reply

    stub = stub or ModelStub()
    app = App(Config(workspace_root=root.resolve(), **cfg), stub, Console(file=out, width=110), ask=ask, interactive=interactive)
    ok = app.handle_command(text) if text.startswith("/") else app.submit(text)
    return app, stub, out.getvalue(), asked, ok


def test_full_interview_writes_agents_md(tmp_path: Path):
    (tmp_path / "how-to-work-with-me.md").write_text("Plan first.", encoding="utf-8")
    app, stub, out, asked, ok = interview(tmp_path, ["1", "/skip", "10 MB, JPEG only", "y"])
    text = (tmp_path / "agents.md").read_text(encoding="utf-8")
    assert ok and "- login: Firebase" in text and "- limits: 10 MB, JPEG only" in text
    assert "- storage (assumed default: Firebase)" in text
    assert "Follow `how-to-work-with-me.md`" in text and "- Rule 7" in text
    assert set(stub.used) == {"qwen3:4b"} and stub.unloaded == ["qwen3.5:4b", "qwen3:4b"]
    assert app.config.model_name == "qwen3.5:4b"
    assert any("Decided so far: login: Firebase" in p for p in stub.prompts)  # later questions know the earlier answers
    assert app.config.rules_source == "agents.md" and "login: Firebase" in app.config.rules_text
    assert "Question 3 of 3" in out and "Files changed: agents.md" in out and check_pairing(app.messages)
    assert len(app.undo) == 1
    app.handle_command("/undo")
    assert not (tmp_path / "agents.md").exists()


def test_declined_file_keeps_decisions_in_chat(tmp_path: Path):
    app, _, out, _, _ = interview(tmp_path, ["1", "/done", "n"])
    assert list(tmp_path.iterdir()) == [] and "No files changed" in out
    assert "- login: Firebase" in app.messages[1]["content"]


@pytest.mark.parametrize("last", ["/stop", KeyboardInterrupt])
def test_stop_writes_nothing(tmp_path: Path, last):
    app, stub, out, asked, _ = interview(tmp_path, ["1", last], auto_approve_edits=True)
    assert list(tmp_path.iterdir()) == [] and "No file was written" in out
    assert "login: Firebase" in app.messages[1]["content"] and stub.unloaded == ["qwen3.5:4b", "qwen3:4b"]


def test_closed_console_does_not_loop(tmp_path: Path):
    app, _, out, asked, _ = interview(tmp_path, [])
    assert len(asked) == 3 and "Interview stopped" in out and len(app.messages) == 1


def test_unusable_questions_fall_back_to_typed_answers(tmp_path: Path):
    app, _, out, _, _ = interview(tmp_path, ["Firebase", "/done", "n"], ModelStub(bad_questions=True))
    assert "What should we decide about: login?" in out and "login: Firebase" in app.messages[1]["content"]


def test_ollama_failure_keeps_the_answers(tmp_path: Path):
    _, stub, out, _, _ = interview(tmp_path, ["1", "y"], ModelStub(fail_at=3))
    assert "Ollama timed out" in out and "- login: Firebase" in (tmp_path / "agents.md").read_text(encoding="utf-8")


def test_current_model_is_used_when_qwen3_is_missing(tmp_path: Path):
    _, stub, out, _, _ = interview(tmp_path, ["/stop"], ModelStub(models=["qwen3.5:4b"]))
    assert set(stub.used) == {"qwen3.5:4b"} and stub.unloaded == [] and "not pulled" in out


def test_no_terminal_means_no_interview(tmp_path: Path):
    _, stub, out, asked, ok = interview(tmp_path, [], interactive=False)
    assert ok is False and asked == [] and stub.used == [] and "needs a terminal" in out


def test_command_without_an_idea_asks_for_one(tmp_path: Path):
    app, stub, _, asked, _ = interview(tmp_path, ["a todo app", "/stop"], text="/interview")
    assert asked == ["What do you want to build?> ", "Your answer> "] and stub.prompts[0] == "a todo app"


def test_own_words_add_a_question_without_asking_first(tmp_path: Path):
    stub = ModelStub(follow_up="who can delete albums")
    app, _, out, asked, _ = interview(tmp_path, ["users can share albums", "1", "/done", "n"], stub)
    assert "Added a question: who can delete albums" in out and asked[:3] == ["Your answer> "] * 3
    assert "Question 1 of 3 · login" in out and "Question 2 of 4 · who can delete albums" in out
    assert "- who can delete albums: Firebase" in app.messages[1]["content"]


def test_the_answer_that_raised_a_question_does_not_settle_it(tmp_path: Path):
    stub = ModelStub(follow_up="who can delete albums", settled={"who can delete albums": "users can share albums"})
    _, _, out, _, _ = interview(tmp_path, ["users can share albums", "1", "/done", "n"], stub)
    assert "Skipped" not in out and "Question 2 of 4 · who can delete albums" in out


def test_settled_or_repeated_follow_up_adds_nothing(tmp_path: Path):
    stub = ModelStub(follow_up="which pools", settled={"which pools": "Firebase"})
    _, _, out, _, _ = interview(tmp_path, ["1", "use my own words", "1", "n"], stub)
    assert 'Skipped "which pools": you already said "Firebase"' in out and "Added" not in out and "Question 3 of 3" in out
    for repeated in ("where storage", "which Cognito to use", "who can delete a comment"):
        _, _, out, _, _ = interview(tmp_path, ["use Cognito", "1", "1", "n"], ModelStub(follow_up=repeated))
        assert "Added" not in out


def test_follow_ups_are_limited(tmp_path: Path):
    stub = ModelStub()
    names = iter(["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])
    real = stub.chat_json

    def chat_json(model, messages, schema, max_tokens=500, temperature=0.2):
        if "next_decision" in schema["properties"]:
            return {"next_decision": f"which {next(names)}"}
        return real(model, messages, schema, max_tokens)

    stub.chat_json = chat_json
    _, _, out, _, _ = interview(tmp_path, ["my own words"] * 7 + ["n"], stub)
    assert out.count("Added a question:") == 4 and "Question 7 of 7" in out


def test_settled_topic_is_skipped_and_said_so(tmp_path: Path):
    stub = ModelStub(settled={"storage": "S3 for files"})
    _, _, out, _, _ = interview(tmp_path, ["Cognito, and S3 for files", "1", "n"], stub)
    assert 'Skipped "storage": you already said "S3 for files"' in out and "Question 2 of 2 · limits" in out


def test_words_the_user_never_said_do_not_skip(tmp_path: Path):
    _, _, out, _, _ = interview(tmp_path, ["1", "1", "1", "n"], ModelStub(settled={"storage": "hosted on Render"}))
    assert "Skipped" not in out and "Question 3 of 3" in out
