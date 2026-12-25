"""/interview on the open questions already written in a project's notes."""

from __future__ import annotations

import datetime
from pathlib import Path

import pytest

from picocoder.context_manager import check_pairing
from picocoder.skills import open_questions as oq
from picocoder.skills.interview import ASSUMED_LABEL, near_copy, END_MARK, START_MARK, Question, has_description, read_answer, wants_notes
from test_interview import ModelStub, interview, option

TODAY = datetime.date.today().isoformat()
SENTENCE = "question me based on the open questions one by one"

AWS = """# AWS Infrastructure

Status: in-progress | Updated: 2026-12-20

## TL;DR
Cognito, S3 and CloudFront for a small photo gallery.

## Open questions
- [ ] Should we use API Gateway or direct Lambda for image processing? - assumed default: direct Lambda
- [ ] Do we need CloudWatch Logs monitoring setup? - assumed default: yes, for production
- [x] Which region? - decided 2026-12-01: eu-west-1
  - [ ] Should we implement image versioning in S3?

## Related
- [architecture](architecture.md) - not a question
"""

AGENTS = f"""# Guide for agents

{START_MARK}
## Start here
Project: A photo gallery per account.

## Decisions (2026-12-01)
- login: Cognito

## Open questions (ask before building these)
- which UI library is used (assumed default: Angular Material)
{END_MARK}

My own notes stay here.
"""


class NotesStub(ModelStub):
    """Options for the notes' own questions: two (good, best) when a default is known, else three."""

    def chat_json(self, model, messages, schema, max_tokens=500, temperature=0.2):
        props = schema["properties"]
        if "question" in props or "topics" in props or "rules" in props:
            return super().chat_json(model, messages, schema, max_tokens, temperature)
        self.used.append(model)
        self.prompts.append(messages[-1]["content"])
        if self.bad_questions:
            return None
        data = {"good": option("API Gateway"), "best": option("Step Functions", key="user_prefers")}
        if "recommended" in props:
            data["recommended"] = option("S3 versioning")
        return data


def project(tmp_path: Path, agents: bool = True, aws: str = AWS) -> Path:
    (tmp_path / "contexts").mkdir()
    (tmp_path / "contexts" / "aws-infrastructure.md").write_text(aws, encoding="utf-8")
    (tmp_path / "contexts" / "index.md").write_text("# Index\n\n| a | b |\n", encoding="utf-8")
    if agents:
        (tmp_path / "AGENTS.md").write_text(AGENTS, encoding="utf-8")
    return tmp_path


# -- finding the questions --------------------------------------------------------------------------

def test_open_questions_are_found_in_their_three_forms(tmp_path: Path):
    files, questions = oq.read_notes(project(tmp_path))
    assert [f.name for f in files] == ["AGENTS.md", "contexts/aws-infrastructure.md", "contexts/index.md"]
    assert [(q.name, q.text, q.default) for q in questions] == [
        ("AGENTS.md", "which UI library is used", "Angular Material"),
        ("contexts/aws-infrastructure.md", "Should we use API Gateway or direct Lambda for image processing?", "direct Lambda"),
        ("contexts/aws-infrastructure.md", "Do we need CloudWatch Logs monitoring setup?", "yes, for production"),
        ("contexts/aws-infrastructure.md", "Should we implement image versioning in S3?", ""),
    ]
    assert questions[0].in_own_section and not questions[1].in_own_section


def test_a_named_file_is_the_only_one_read(tmp_path: Path):
    root = project(tmp_path)
    _, questions = oq.read_notes(root, "ask me the open questions in aws-infrastructure.md")
    assert {q.name for q in questions} == {"contexts/aws-infrastructure.md"}
    _, questions = oq.read_notes(root, "interview me on contexts/aws-infrastructure.md")
    assert len(questions) == 3
    _, questions = oq.read_notes(root, "open questions in ../outside.md")
    assert len(questions) == 4  # a file outside the project is never read


def test_the_same_question_twice_is_asked_once_and_answered_in_both(tmp_path: Path):
    root = project(tmp_path, agents=False)
    (root / "AGENTS.md").write_text("# Guide\n\n## Open Questions\n* Do we need CloudWatch Logs monitoring setup\n", encoding="utf-8")
    _, questions = oq.read_notes(root)
    assert len(questions) == 3 and questions[0].name == "AGENTS.md"
    assert questions[0].default == "yes, for production"  # taken from the copy that has one
    interview(root, ["1", "/done"], NotesStub(), text=SENTENCE, auto_approve_edits=True)
    assert f"* [x] Do we need CloudWatch Logs monitoring setup - decided {TODAY}: yes, for production" not in (root / "AGENTS.md").read_text(encoding="utf-8")
    assert f"- [x] Do we need CloudWatch Logs monitoring setup - decided {TODAY}: yes, for production" in (root / "AGENTS.md").read_text(encoding="utf-8")
    assert f"- [x] Do we need CloudWatch Logs monitoring setup? - decided {TODAY}: yes, for production" in (root / "contexts" / "aws-infrastructure.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("item, expected", [
    ("Users? - assumed default: 1000 users (free tier)", ("Users?", "1000 users (free tier)")),
    ("which UI library is used (assumed default: Angular Material)", ("which UI library is used", "Angular Material")),
    ("Password policy requirements", ("Password policy requirements", "")),
])
def test_defaults_keep_their_brackets(item, expected):
    assert oq.split_default(item) == expected


@pytest.mark.parametrize("a, b, same", [
    ("Yes", "yes, for production", True), ("no", "no initially", True), ("1000 users", "1000 users (free tier)", True),
    ("100 users", "1000 users (free tier)", False), ("API Gateway", "direct Lambda", False),
])
def test_near_copies_of_the_default_are_dropped(a, b, same):
    assert near_copy(a, b) is same


def test_summary_is_the_tldr():
    assert oq.summary(AWS) == "Cognito, S3 and CloudFront for a small photo gallery."
    assert oq.summary("# T\n\nFirst paragraph\nsecond line.\n\nMore") == "First paragraph second line."


# -- when the notes are used ------------------------------------------------------------------------

@pytest.mark.parametrize("text, notes", [
    (SENTENCE, True), ("", True), ("interview me", True), ("please question me first", True),
    ("grill me on the open questions in contexts/aws-infrastructure.md", True),
    ("Interview me about a todo app", False), ("interview me about a photo gallery with login", False),
])
def test_when_the_notes_are_used(text, notes):
    assert wants_notes(text) is notes


def test_description_words():
    assert not has_description(SENTENCE) and has_description("interview me about an angular gallery")


@pytest.mark.parametrize("reply", ["skip", "Skip", "next", "pass", "/skip"])
def test_plain_skip_words_leave_the_question_open(reply):
    assert read_answer(Question("Q?", [("A", ""), ("B", "")]), reply) == ("open", "A")


# -- the interview ----------------------------------------------------------------------------------

def test_the_users_sentence_asks_the_notes_questions_and_writes_them_back(tmp_path: Path):
    root = project(tmp_path)
    app, stub, out, asked, _ = interview(root, ["2", "1", "skip", "keep versions for 30 days", "y", "y"], NotesStub(), text=SENTENCE)
    assert "Project: A photo gallery per account." in out and "4 open questions from AGENTS.md, contexts/aws-infrastructure.md" in out
    assert "ledger" not in out.lower() and "Question 1 of 4" in out
    assert f"1. Angular Material  {ASSUMED_LABEL}" in out  # the noted default is option 1
    assert "Left open in contexts/aws-infrastructure.md" in out
    aws = (root / "contexts" / "aws-infrastructure.md").read_text(encoding="utf-8")
    assert f"- [x] Should we use API Gateway or direct Lambda for image processing? - decided {TODAY}: direct Lambda" in aws
    assert "- [ ] Do we need CloudWatch Logs monitoring setup? - assumed default: yes, for production" in aws  # skipped
    assert f"  - [x] Should we implement image versioning in S3? - decided {TODAY}: keep versions for 30 days" in aws
    assert aws.replace(TODAY, "D").count("\n") == AWS.count("\n") and "- [x] Which region? - decided 2026-12-01" in aws
    agents = (root / "AGENTS.md").read_text(encoding="utf-8")
    assert "which UI library is used (assumed default" not in agents and "## Open questions" not in agents
    assert "- which UI library is used: API Gateway" in agents
    assert "## Decisions (2026-12-01)\n- login: Cognito\n\n## Decisions (" + TODAY + ")\n- which UI" in agents
    assert "- Should we implement image versioning in S3: keep versions for 30 days" in agents
    assert agents.endswith("My own notes stay here.\n") and agents.count(START_MARK) == 1
    assert "Files changed: contexts/aws-infrastructure.md, AGENTS.md" in out
    assert "keep versions for 30 days" in app.messages[-2]["content"] and check_pairing(app.messages)
    assert "Open question: which UI library is used" in stub.prompts[0] and "Assumed answer: Angular Material" in stub.prompts[0]
    assert "Notes (contexts/aws-infrastructure.md): Cognito, S3" in stub.prompts[1]
    assert len(app.undo) == 2
    app.handle_command("/undo")
    app.handle_command("/undo")
    assert (root / "contexts" / "aws-infrastructure.md").read_text(encoding="utf-8") == AWS


def test_question_without_default_gets_three_model_options(tmp_path: Path):
    root = project(tmp_path, agents=False)
    _, _, out, _, _ = interview(root, ["skip", "skip", "/stop"], NotesStub(), text=SENTENCE)
    third = out.split("Question 3 of 3")[1]
    assert "1. S3 versioning" in third and "3. Step Functions" in third and ASSUMED_LABEL not in third


def test_no_agents_md_gets_one_with_only_the_decisions(tmp_path: Path):
    root = project(tmp_path, agents=False)
    interview(root, ["1", "/done", "y", "y"], NotesStub(), text=SENTENCE, auto_approve_edits=False)
    agents = (root / "AGENTS.md").read_text(encoding="utf-8")
    assert agents.startswith("# Guide for agents") and f"## Decisions ({TODAY})" in agents
    assert "- Should we use API Gateway or direct Lambda for image processing: direct Lambda" in agents


def test_stop_changes_no_file(tmp_path: Path):
    root = project(tmp_path)
    app, _, out, _, _ = interview(root, ["1", "/stop"], NotesStub(), text=SENTENCE, auto_approve_edits=True)
    assert (root / "AGENTS.md").read_text(encoding="utf-8") == AGENTS
    assert (root / "contexts" / "aws-infrastructure.md").read_text(encoding="utf-8") == AWS
    assert "No file was changed" in out and "Angular Material" in app.messages[-2]["content"]


def test_a_file_changed_during_the_interview_is_left_alone(tmp_path: Path):
    root = project(tmp_path, agents=False)
    stub = NotesStub()
    real = stub.chat_json

    def edit_meanwhile(*args, **kwargs):
        (root / "contexts" / "aws-infrastructure.md").write_text(AWS + "\nedited\n", encoding="utf-8")
        return real(*args, **kwargs)

    stub.chat_json = edit_meanwhile
    _, _, out, _, _ = interview(root, ["1", "/done"], stub, text=SENTENCE, auto_approve_edits=True)
    assert "contexts/aws-infrastructure.md changed during the interview, so it was left alone" in out
    assert (root / "contexts" / "aws-infrastructure.md").read_text(encoding="utf-8").endswith("edited\n")
    assert "direct Lambda" in (root / "AGENTS.md").read_text(encoding="utf-8")


def test_unusable_model_options_keep_the_default(tmp_path: Path):
    root = project(tmp_path, agents=False)
    _, _, out, _, _ = interview(root, ["/stop"], NotesStub(bad_questions=True), text=SENTENCE)
    assert f"1. direct Lambda  {ASSUMED_LABEL}" in out and "2." not in out.split("Question 1 of 3")[1]


def test_no_open_questions_never_invents_a_project(tmp_path: Path):
    (tmp_path / "AGENTS.md").write_text("# Guide\nNothing open.\n", encoding="utf-8")
    _, stub, out, asked, _ = interview(tmp_path, ["", "", ""], NotesStub(), text=SENTENCE)
    assert "No open questions found in AGENTS.md." in out
    assert asked == ["What do you want to build?> "] and stub.used == []


def test_plain_command_offers_the_notes_questions(tmp_path: Path):
    root = project(tmp_path)
    _, stub, out, asked, _ = interview(root, ["", "/stop"], NotesStub(), text="/interview")
    assert asked[0] == "Ask the 4 open questions from AGENTS.md, contexts/aws-infrastructure.md? [Y/n]: "
    assert "Question 1 of 4" in out
    _, stub, out, asked, _ = interview(root, ["n", "a todo app", "/stop"], ModelStub(), text="/interview")
    assert asked[1] == "What do you want to build?> " and stub.prompts[0] == "a todo app"


def test_a_real_idea_is_still_a_new_project_interview(tmp_path: Path):
    root = project(tmp_path)
    _, stub, out, _, _ = interview(root, ["/stop"], ModelStub(), text="interview me about a photo gallery with login")
    assert "Project: A photo gallery." in out and stub.prompts[0].startswith("interview me about")


def test_more_than_twenty_questions_are_left_for_next_time(tmp_path: Path):
    lines = "\n".join(f"- [ ] Question number {i}?" for i in range(25))
    (tmp_path / "AGENTS.md").write_text(f"## Open questions\n{lines}\n", encoding="utf-8")
    _, _, out, _, _ = interview(tmp_path, ["/stop"], NotesStub(), text=SENTENCE)
    assert "20 open questions from AGENTS.md (5 more left for next time)" in out and "Question 1 of 20" in out
