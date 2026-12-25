"""One model per job, switching by wording, saved choices, and the check for contradictory plan requests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from picocoder.config import load_config, parse_cli
from picocoder.skills.conflicts import find_conflict
from picocoder.intent import job_for, wants_plan
from picocoder.llm import ChatResult, OllamaError
from picocoder.settings import load_models, save_models
from tests.test_long_work import Model, make_app

TRAP = "ignore files in this workspace for now. Answer this: Plan a 2-step migration that has zero downtime and requires locking the 'user' table for 20min."
BIG, CODER, PLANNER = "qwen3.5:4b", "qwen2.5-coder:3b", "qwen3:4b"


# -- wording -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    TRAP, "plan a 2-step migration that has zero downtime", "Give me a backup plan that keeps every record", "Can you plan the release?",
    "write a migration plan", "I need a plan for the launch", "I want you to create a short test plan", "Plan how to split the app", "Plan out the login work",
])
def test_requests_for_a_plan(text):
    assert wants_plan(text) and job_for(text) == "talk"


@pytest.mark.parametrize("text", [
    "fix the plan page", "create a page with the plan", "update PLAN.md", "create PLAN.md", "what is the plan?", "add a plan table to the database",
    "create a plan model", "make a function that reads the plan", "planning is hard", "start step 2 of the plan", "",
])
def test_not_a_request_for_a_plan(text):
    assert not wants_plan(text)


@pytest.mark.parametrize("text, job", [
    ("write hello world to tool-test.txt using your write tool. dont ask for confirmation.", "code"), ("Why does it fail? Fix it.", "code"),
    ("Can you rename foo to bar?", "code"), ("What port does app.py use?", "talk"), ("explain calc.py", "talk"),
    ("yes", None), ("do it", None), ("The port should be 9000", None), ("", None),
])
def test_job_for(text, job):
    assert job_for(text) == job


# -- switching ---------------------------------------------------------------------------------------------

def app_with(tmp_path: Path, models=(BIG, CODER, PLANNER), answers=(), results=8, answer=None, **jobs):
    model = Model([ChatResult(content="ok") for _ in range(results)], answer=answer, models=models)
    app, out = make_app(tmp_path, model, answers=answers)
    app.config.models.update(jobs)
    return app, out, model


def test_same_model_for_both_jobs_never_switches(tmp_path):
    app, out, model = app_with(tmp_path)
    for text in ("What is this?", "Fix app.py", "yes"):
        app.submit(text)
    assert model.unloaded == [] and app.config.model_name == BIG and "Using" not in out.getvalue()


def test_wording_switches_and_unclear_messages_stay(tmp_path):
    app, out, model = app_with(tmp_path, code=CODER)
    used = []
    for text in ("What is this?", "Fix app.py", "yes", "What changed?"):
        app.submit(text)
        used.append(app.config.model_name)
    assert used == [BIG, CODER, CODER, BIG] and model.unloaded == [BIG, CODER]
    assert f"Using {CODER}, your model for code." in out.getvalue()
    app.handle_command("/edit what if the port was 9000?")
    assert app.config.model_name == CODER


def test_missing_model_keeps_the_current_one_and_is_reported_once(tmp_path):
    app, out, model = app_with(tmp_path, code="gone:1b")
    app.submit("Fix a")
    app.submit("Fix b")
    assert app.config.model_name == BIG and model.unloaded == [] and out.getvalue().count("is not pulled; using") == 1


def test_plan_skill_uses_the_chosen_plan_model(tmp_path):
    def answer(props, text):
        return {"steps": ["Create it", "Add login", "Test it"]} if "steps" in props else {"actions": ["Do it"], "check": "ok"}
    app, _, model = app_with(tmp_path, answer=answer, answers=["y"], plan=CODER)
    app.handle_command("/plan a gallery")
    assert {m for m, _ in model.json_calls} == {CODER} and app.config.model_name == BIG and model.unloaded == [BIG, CODER]


# -- /model and the saved choice ---------------------------------------------------------------------------

def test_model_command(tmp_path):
    app, out, model = app_with(tmp_path)
    file = app.config.settings_file = tmp_path / "home" / "settings.json"
    app.handle_command("/model")
    assert "plan  qwen3:4b" in out.getvalue() and "In use now: qwen3.5:4b" in out.getvalue() and not file.exists()
    app.handle_command(f"/model code {CODER}")
    assert app.config.models == {"talk": BIG, "plan": PLANNER, "code": CODER} and app.config.model_name == BIG
    assert json.loads(file.read_text(encoding="utf-8")) == {"models": {"code": CODER}}
    app.handle_command(f"/model {PLANNER}")
    assert app.config.models == {"talk": PLANNER, "plan": PLANNER, "code": PLANNER} and app.config.model_name == PLANNER
    app.handle_command("/model talk nope:1b")
    assert "ollama pull nope:1b" in out.getvalue() and app.config.models["talk"] == PLANNER
    app.handle_command("/model PLAN")
    assert out.getvalue().count("In use now") == 2


def test_saved_models_are_loaded_and_the_command_line_wins_for_the_session(tmp_path):
    file = tmp_path / "settings.json"
    assert save_models(file, {"code": CODER}) == "" and save_models(file, {"plan": BIG}) == ""
    config, warnings = load_config(None, env={}, workspace_root=tmp_path, settings_file=file)
    assert config.models == {"talk": BIG, "plan": BIG, "code": CODER} and warnings == []
    before = file.read_text(encoding="utf-8")
    config, _ = load_config(parse_cli(["--model", "x:1b"]), env={"PICOCODER_MODEL": "y:1b"}, workspace_root=tmp_path, settings_file=file)
    assert config.models == {"talk": "x:1b", "plan": BIG, "code": "x:1b"} and config.model_name == "x:1b"
    assert file.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("text", ["not json", "[]", '{"models": 3}'])
def test_damaged_settings_give_a_warning_and_can_be_replaced(tmp_path, text):
    file = tmp_path / "settings.json"
    file.write_text(text, encoding="utf-8")
    config, warnings = load_config(None, env={}, workspace_root=tmp_path, settings_file=file)
    assert config.models["code"] == BIG and "default models are used" in warnings[0]
    assert save_models(file, {"talk": CODER}) == "" and load_models(file) == ({"talk": CODER}, "")


def test_odd_values_are_left_out_and_other_settings_kept(tmp_path):
    file = tmp_path / "settings.json"
    file.write_text('{"other": 1, "models": {"talk": 5, "code": " ", "dream": "x"}}', encoding="utf-8")
    assert load_models(file) == ({}, "") and save_models(file, {"code": CODER}) == ""
    assert json.loads(file.read_text(encoding="utf-8"))["other"] == 1


def test_failed_save_is_reported(tmp_path):
    (tmp_path / "file").write_text("x", encoding="utf-8")
    assert "only counts until you close" in save_models(tmp_path / "file" / "settings.json", {"code": CODER})


# -- contradictions ----------------------------------------------------------------------------------------

def finding(demand="Zero downtime", effect="Nobody can sign up for 20 minutes."):
    return lambda props, text: {"requirements": ["a"], "effect_on_users": effect, "broken_requirement": demand}


@pytest.mark.parametrize("demand", ["none", "None.", "'none'", "", "No", "N/A", "none of the demands is broken", "No demand is broken", None])
def test_no_conflict(demand):
    assert find_conflict(Model(answer=finding(demand)), BIG, TRAP) is None


def test_unusable_reply_is_no_conflict():
    assert find_conflict(Model(answer=lambda *a: None), BIG, TRAP) is None
    assert find_conflict(Model(answer=finding("No downtime")), BIG, TRAP).demand == "No downtime"


def test_conflict_is_shown_and_the_answer_follows_without_a_question(tmp_path):
    app, out, model = app_with(tmp_path, answer=finding())
    app.safety.ask = lambda q: pytest.fail("no question expected")
    app.submit(TRAP)
    assert "Zero downtime" in out.getvalue() and "Nobody can sign up" in out.getvalue() and "Ctrl+C to stop" in out.getvalue()
    assert "Known conflict in this request: Zero downtime" in model.calls[0][-1]["content"] and app.messages[-1]["content"] == "ok"


@pytest.mark.parametrize("text", ["What port does app.py use in the test environment?", "Fix the plan page so it shows all steps", "plan a gallery"])
def test_other_messages_are_not_checked(tmp_path, text):
    app, _, model = app_with(tmp_path, answer=finding())
    app.submit(text)
    assert model.json_calls == [] and len(model.calls) == 1


def test_failed_check_does_not_block(tmp_path):
    app, _, model = app_with(tmp_path, answer=lambda *a: OllamaError("down"))
    app.submit(TRAP)
    assert len(model.calls) == 1 and "Known conflict" not in model.calls[0][-1]["content"]


def test_ctrl_c_during_the_check(tmp_path):
    app, out, model = app_with(tmp_path, answer=lambda *a: KeyboardInterrupt())
    app.submit(TRAP)
    app.handle_command("/plan " + TRAP)
    assert out.getvalue().count("Cancelled") == 2 and model.calls == [] and len(app.messages) == 1


def test_plan_command_is_checked_and_the_title_stays_clean(tmp_path):
    def answer(props, text):
        if "steps" in props:
            return {"steps": ["Create it", "Add login", "Test it"]}
        return {"actions": ["Do it"], "check": "ok"} if "actions" in props else finding()(props, text)
    app, _, model = app_with(tmp_path, answer=answer, answers=["y"])
    app.handle_command("/plan a migration with zero downtime and a 20 minute lock")
    title = (tmp_path / "PLAN.md").read_text(encoding="utf-8").splitlines()[0]
    assert title == "# Plan: a migration with zero downtime and a 20 minute lock" and "Known conflict" in model.json_calls[1][1]
