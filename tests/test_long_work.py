"""Long answers, long chats and long plans: auto-continue, /compress and the plan skill."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from picocoder.compress import SUMMARY_START, build_summary, split_at_last_request, transcript
from picocoder.config import Config, load_config
from picocoder.context_manager import check_pairing
from picocoder.llm import ChatResult, OllamaError, is_repeating, join_replies
from picocoder.main import App
from picocoder.skills import find_skill
from picocoder.skills.plan import add_deployment, build_plan, clean_outline, fill_step, rules_part, step_lines, Step
from tests.test_interview import ORIGINAL_PROMPT
from tests.test_llm_parsing import FakeClient, _call


class Model(FakeClient):
    """FakeClient that also answers forced-format requests from a function."""

    def __init__(self, results=(), answer=None, models=("qwen3.5:4b", "qwen3:4b")):
        super().__init__(list(results))
        self.answer, self.models, self.json_calls, self.unloaded = answer, list(models), [], []

    def list_models(self):
        return self.models

    def unload(self, model):
        self.unloaded.append(model)

    def chat_json(self, model, messages, schema, max_tokens=500, temperature=0.2):
        self.json_calls.append((model, messages[-1]["content"]))
        reply = self.answer(schema["properties"], messages[-1]["content"])
        if isinstance(reply, BaseException):
            raise reply
        return reply


def make_app(root: Path, model, answers=("y",), **cfg):
    out, replies = io.StringIO(), list(answers)
    config, _ = load_config(None, env={}, workspace_root=root)
    for key, value in cfg.items():
        setattr(config, key, value)
    return App(config, model, Console(file=out, width=110), ask=lambda q: replies.pop(0) if replies else ""), out


# -- auto-continue ----------------------------------------------------------------------------------

def cut(text, **kw):
    return ChatResult(content=text.strip(), raw=text, truncated=True, **kw)


def test_cut_off_answer_is_continued_and_printed_once(tmp_path: Path):
    model = Model([cut("Use axios for HTTP"), cut(" requests and "), ChatResult(content="S3.", raw="S3.")])
    app, out = make_app(tmp_path, model)
    app.run_turn("describe the setup in detail please")
    assert app.messages[-1]["content"] == "Use axios for HTTP requests and S3."
    assert out.getvalue().count("Use axios") == 1 and "not complete" not in out.getvalue()
    assert model.calls[1][-1] == {"role": "assistant", "content": "Use axios for HTTP"}
    assert [m["role"] for m in app.messages] == ["system", "user", "assistant"]


def test_continuing_stops_after_three_times(tmp_path: Path):
    model = Model([cut(f"part {w} ") for w in ("one", "two", "three", "four", "five")])
    app, out = make_app(tmp_path, model)
    app.run_turn("write it all down")
    assert len(model.calls) == 4 and "still cut off after 3 continuations" in out.getvalue()


def test_failure_while_continuing_keeps_the_text(tmp_path: Path):
    model = Model([cut("first half ")])
    real = model.chat
    model.chat = lambda *a: real(*a) if model.results else (_ for _ in ()).throw(OllamaError("gone"))
    app, out = make_app(tmp_path, model)
    app.run_turn("write it all down")
    assert app.messages[-1]["content"] == "first half" and "Could not continue: gone" in out.getvalue()


def test_join_moves_late_thinking_out_of_the_answer():
    joined = join_replies(cut("Okay, the user wants"), ChatResult(content="Answer", raw=" a plan.\n</think>\nAnswer"))
    assert joined.content == "Answer" and joined.thinking == "Okay, the user wants a plan."
    joined = join_replies(cut("Half ", thinking="native idea"), ChatResult(content="done", raw="done"))
    assert joined.content == "Half done" and joined.thinking == "native idea"


def test_answer_left_in_the_thinking_is_shown_and_kept(tmp_path: Path):
    # As in Frederic's session: the continuation ends with a bare </think>, so the whole answer counts as thinking.
    model = Model([cut("## Project Status\n- AGENTS.md"), ChatResult(content="", raw=" exists\n</think>")])
    app, out = make_app(tmp_path, model)
    app.run_turn("analyze the project")
    text = out.getvalue()
    assert "from the model's thinking" in text and "put its answer in its thinking" in text and "Thinking ·" not in text
    assert "## Project Status" in app.messages[-1]["content"] and "AGENTS.md exists" in app.messages[-1]["content"]
    record = json.loads((tmp_path / ".picocoder" / "last-replies.json").read_text(encoding="utf-8"))
    assert record[-1]["answer_from_thinking"] is True and record[-1]["parts"][1]["raw"] == " exists\n</think>"


def test_thinking_with_a_tool_call_is_not_an_answer(tmp_path: Path):
    model = Model([ChatResult(thinking='{"name": "read_file", "arguments": {"path": "a.py"}}')])
    app, out = make_app(tmp_path, model)
    app.run_turn("analyze the project")
    assert "from the model's thinking" not in out.getvalue() and app.messages[-1]["content"] == ""


def test_raw_record_keeps_the_last_five_and_cuts_long_text(tmp_path: Path):
    model = Model([ChatResult(content=f"answer {i}", raw=f"answer {i}" + "x" * (25_000 if i == 6 else 0)) for i in range(7)])
    app, _ = make_app(tmp_path, model)
    for i in range(7):
        app.run_turn(f"question {i}")
    record = json.loads((tmp_path / ".picocoder" / "last-replies.json").read_text(encoding="utf-8"))
    assert len(record) == 5 and record[0]["final_content"] == "answer 2"
    assert len(record[-1]["parts"][0]["raw"]) == 20_000 and (tmp_path / ".picocoder" / ".gitignore").exists()


def test_broken_raw_record_is_replaced(tmp_path: Path):
    (tmp_path / ".picocoder").mkdir()
    (tmp_path / ".picocoder" / "last-replies.json").write_text("not json", encoding="utf-8")
    app, _ = make_app(tmp_path, Model([ChatResult(content="hi", raw="hi")]))
    app.run_turn("hello")
    assert len(json.loads((tmp_path / ".picocoder" / "last-replies.json").read_text(encoding="utf-8"))) == 1


def test_repeating_is_detected_but_a_normal_list_is_not():
    assert is_repeating("\n".join(f"{i}. Understand the project iteration before you start" for i in range(20)))
    assert is_repeating("the same words again and again, " * 20)
    assert not is_repeating("\n".join(f"{i}. {w} is a step of its own" for i, w in enumerate("abcdefghijklmnop")))
    assert not is_repeating("short")


def test_long_answer_stays_in_the_chat(tmp_path: Path):
    text = "\n".join(f"line {i} {chr(97 + i % 26) * (i % 17 + 3)} {i * 7919}" for i in range(400))
    app, _ = make_app(tmp_path, Model([ChatResult(content=text)]))
    app.run_turn("write it all down")
    kept = app.messages[-1]["content"]
    assert 4000 < len(kept) < 5000 and kept.startswith("line 0") and kept.endswith(text[-20:])


# -- compress --------------------------------------------------------------------------------------------

SUMMARY = {"facts": ["The dev server uses port 8123."]}


def long_chat(app, turns=4):
    for i in range(turns):
        app.messages += [
            {"role": "user", "content": f"request {i} " + "words " * 120},
            {"role": "assistant", "content": "", "tool_calls": [_call("read_file", path=f"src/f{i}.ts")]},
            {"role": "tool", "content": "data " * 200, "tool_name": "read_file"},
            {"role": "assistant", "content": f"answer {i} " + "words " * 120},
        ]


def test_compress_command(tmp_path: Path):
    model = Model(answer=lambda props, text: SUMMARY)
    app, out = make_app(tmp_path, model)
    long_chat(app)
    before = app.used_tokens()
    app.handle_command("/compress")
    summary = app.messages[1]["content"]
    assert summary.startswith(SUMMARY_START) and "port 8123" in summary and "Last request before this summary: request 3 words" in summary
    assert "Files: src/f0.ts, src/f1.ts, src/f2.ts, src/f3.ts" in summary
    assert len(app.messages) == 3 and app.used_tokens() < before / 2 and "Compressed:" in out.getvalue()
    assert model.json_calls[0][0] == "qwen3.5:4b"


def test_full_context_compresses_before_dropping(tmp_path: Path):
    model = Model([ChatResult(content="ok")], answer=lambda props, text: SUMMARY)
    app, out = make_app(tmp_path, model)
    long_chat(app, 6)
    app.run_turn("now change the header")
    sent = [m["content"] for m in model.calls[0]]
    assert "port 8123" in sent[1] and sent[-1] == "now change the header" and check_pairing(app.messages)
    assert "nearly full" in out.getvalue() and "context pruned" not in out.getvalue()


@pytest.mark.parametrize("reply", [None, {"facts": []}, OllamaError("down")])
def test_failed_compress_changes_nothing(tmp_path: Path, reply):
    app, _ = make_app(tmp_path, Model(answer=lambda props, text: reply))
    long_chat(app)
    before = list(app.messages)
    app.handle_command("/compress")
    assert app.messages == before


def test_short_chat_is_not_compressed(tmp_path: Path):
    model = Model(answer=lambda *a: SUMMARY)
    app, out = make_app(tmp_path, model)
    app.handle_command("/compress")
    assert model.json_calls == [] and "still short" in out.getvalue()


def test_second_compress_keeps_earlier_files_and_summary_text():
    old = build_summary(SUMMARY, [{"role": "assistant", "content": "x " * 900, "tool_calls": [_call("read_file", path="a.ts")]}])
    later = old + [{"role": "user", "content": "more " * 400}]
    assert "Files: a.ts" in build_summary(SUMMARY, later)[0]["content"]
    assert "port 8123" in transcript(later, 3000) and len(transcript(later * 20, 3000)) <= 3000
    assert split_at_last_request(later) == 2


# -- plans ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "give me a detailed plan", "I want a detailed implementation plan for this", "Can you write a step-by-step plan?",
    "make it a handover", "create a handover", "proceed with the detailed plan", "detailed plan please",
])
def test_plan_trigger(text):
    assert find_skill(text).name == "plan"


@pytest.mark.parametrize("text", [
    "implement the detailed plan", "create the login page based on the detailed plan", "what is a plan?", "fix the plan page",
    "don't write a detailed plan", "start step 2 of the plan", "explain PLAN.md", "update the implementation plan",
    # text for the chat, not PLAN.md (2026-12-19)
    "make it a handover prompt", "make a hand over prompt from this analyzation", "write a handover message for the next agent",
])
def test_plan_no_trigger(text):
    assert getattr(find_skill(text), "name", "") != "plan"


def test_interview_wins_when_both_are_asked():
    assert find_skill(ORIGINAL_PROMPT + " Then write a detailed plan.").name == "interview"


AGENTS = "# Guide\n## Start here\nProject: A gallery.\n## Decisions (2026-12-15)\n- storage: S3\n- login: Cognito\n## Open questions\n- size limit\n"
OUTLINE = {"steps": ["1. Create the project", "Add login", "Exclude real-time features", "Upload images", "Deploy"]}


def detail(title):
    return {"actions": [f"Do {title} first", "Then test"], "new_files": [f"src/{title}.ts"], "changed_files": [], "commands": ["git status"],
            "check": "It runs.", "watch_out": ["Expired tokens"]}


def planner(fail_on=None, error=None):
    def answer(props, text):
        if "steps" in props:
            return OUTLINE
        title = text.rsplit(": ", 1)[1]
        return error if title == fail_on else detail(title)
    return answer


def test_plan_is_written_step_by_step_and_works_as_a_handover(tmp_path: Path):
    (tmp_path / "AGENTS.md").write_text(AGENTS, encoding="utf-8")
    (tmp_path / "how-to-work-with-me.md").write_text("Plan first.", encoding="utf-8")
    model = Model(answer=planner())
    app, out = make_app(tmp_path, model)
    assert app.submit("give me a detailed plan") is True
    text = (tmp_path / "PLAN.md").read_text(encoding="utf-8")
    assert text.startswith("# Plan: A gallery.") and "Read first: `how-to-work-with-me.md`, `AGENTS.md`" in text
    assert "- storage: S3" in text and "- size limit" in text and "real-time" not in text
    assert [line for line in text.splitlines() if line.startswith("### ")] == [
        "### [ ] 1. Create the project", "### [ ] 2. Add login", "### [ ] 3. Upload images", "### [ ] 4. Deploy"]
    assert "1. Do Add login first" in text and "**Watch out:**" in text
    assert {m for m, _ in model.json_calls} == {"qwen3:4b"} and model.unloaded == ["qwen3.5:4b", "qwen3:4b"]
    assert "Step 4 of 4" in out.getvalue() and "Files changed: PLAN.md" in out.getvalue()
    lines = text.splitlines()
    for entry in app.messages[1]["content"].splitlines():
        if entry.startswith("2. "):
            start, end = entry.rsplit("lines ", 1)[1].rstrip(")").split("-")
            assert lines[int(start) - 1] == "### [ ] 2. Add login" and lines[int(end)].startswith(("", "### [ ] 3"))
    app.handle_command("/undo")
    assert not (tmp_path / "PLAN.md").exists()


@pytest.mark.parametrize("error", [KeyboardInterrupt(), OllamaError("down")])
def test_interrupted_plan_keeps_the_finished_steps(tmp_path: Path, error):
    app, out = make_app(tmp_path, Model(answer=planner("Upload images", error)))
    app.handle_command("/plan a gallery")
    text = (tmp_path / "PLAN.md").read_text(encoding="utf-8")
    assert "1. Do Add login first" in text and text.count("_Not written yet.") == 2 and "2 step(s)" in out.getvalue()


def test_stopped_plan_asks_before_saving_even_in_auto_on(tmp_path: Path):
    app, out = make_app(tmp_path, Model(answer=planner("Upload images", KeyboardInterrupt())), answers=["n"], auto_approve_edits=True)
    app.handle_command("/plan a gallery")
    assert not (tmp_path / "PLAN.md").exists() and "saving asks, whatever the auto mode" in out.getvalue()
    assert app.config.auto_approve_edits is True  # the auto mode itself is unchanged


def test_finished_plan_follows_auto_on(tmp_path: Path):
    app, out = make_app(tmp_path, Model(answer=planner()), answers=[], auto_approve_edits=True)
    app.handle_command("/plan a gallery")
    assert (tmp_path / "PLAN.md").exists() and "auto-approved" in out.getvalue() and "saving asks" not in out.getvalue()


def test_no_files_message_answers_in_chat_without_a_skill(tmp_path: Path):
    model = Model([ChatResult(tool_calls=[_call("create_file", path="HANDOVER.md", content="x")]), ChatResult(content="Start with step 1.")],
                  answer=planner())
    app, out = make_app(tmp_path, model, auto_approve_edits=True)
    app.submit("make a hand over prompt from this analyzation. dont create any file. the prompt's purpose is just so that "
               "the next agent will know exactly where to start for the next steps.")
    assert model.json_calls == [] and not (tmp_path / "PLAN.md").exists() and not (tmp_path / "HANDOVER.md").exists()
    assert "You asked for no files" in out.getvalue() and "said not to create or change files" in str(model.calls[1])
    assert app.messages[-1]["content"] == "Start with step 1."


def test_no_files_does_not_block_the_slash_command(tmp_path: Path):
    app, _ = make_app(tmp_path, Model(answer=planner()), answers=["y"])
    app.handle_command("/plan a gallery, no files")
    assert (tmp_path / "PLAN.md").exists()


def test_declined_plan_is_not_saved(tmp_path: Path):
    app, _ = make_app(tmp_path, Model(answer=planner()), answers=["n"])
    app.handle_command("/plan a gallery")
    assert list(tmp_path.iterdir()) == [] and "2. Add login" in app.messages[1]["content"]


def test_plan_needs_a_subject_and_a_usable_outline(tmp_path: Path):
    app, out = make_app(tmp_path, Model(answer=planner()), answers=[""])
    app.handle_command("/plan")
    assert "Nothing to plan yet" in out.getvalue()
    app, out = make_app(tmp_path, Model(answer=lambda *a: None))
    app.handle_command("/plan a gallery")
    assert "no usable outline" in out.getvalue() and list(tmp_path.iterdir()) == []


def test_plan_helpers():
    assert [s.title for s in clean_outline({"steps": ["Step 1: Set up", "Set up", "2) Test", "No login"]})] == ["Set up", "Test"]
    assert rules_part(AGENTS, "Decisions") == ["- storage: S3", "- login: Cognito"] and rules_part("", "Decisions") == []
    step = Step("x")
    assert fill_step(step, {"actions": ["a"], "new_files": ["npm install x", "src/a.ts (created)"]}) and step.files == ["src/a.ts"]
    assert not fill_step(Step("x"), {"actions": []})
    steps = [Step("Build")]
    add_deployment(steps, "## Decisions\n- where the app is hosted: Amplify")
    add_deployment(steps, "## Decisions\n- where the app is hosted: Amplify")
    assert [s.title for s in steps] == ["Build", "Deploy the application to the chosen host"]
    content = build_plan("P", [Step("A", ["x"]), Step("B", ["y"])], "", [], "m", "d")
    lines = content.splitlines()
    spans = [e.rsplit("lines ", 1)[1].rstrip(")").split("-") for e in step_lines(content)]
    assert [lines[int(a) - 1] for a, _ in spans] == ["### [ ] 1. A", "### [ ] 2. B"] and int(spans[1][1]) == len(lines)
