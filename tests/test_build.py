"""/build: one plan step at a time, with commands asked, files written one by one, and reasons to stop."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from picocoder.skills import find_skill
from picocoder.skills.build import build_errors, matches, parse_plan
from picocoder.skills.plan import Step, build_plan, create_angular
from tests.test_long_work import Model, make_app

RULES = "Project: an Angular gallery\n\n## Decisions\n- who sees images: signed in users see their own images\n"
GOOD = "export interface Image {\n  id: string;\n}"
MODEL_STEP = Step("Create the image model", ["Create the Image interface with an id"], ["src/app/image.model.ts"], check="It builds.")


class Shell:
    """Answers commands from (part of the command -> (code, output)) and remembers them."""

    def __init__(self, replies=None):
        self.replies, self.ran = replies or {}, []

    def __call__(self, command, timeout):
        self.ran.append(command)
        for part, reply in self.replies.items():
            if part in command:
                return reply.pop(0) if isinstance(reply, list) else reply
        return 0, "fine"


def project(tmp_path: Path, steps, files=(GOOD,), answers=None, shell=None, auto=True, angular=True, text=None):
    root = tmp_path / "shop"
    root.mkdir(exist_ok=True)
    (root / "AGENTS.md").write_text(RULES, encoding="utf-8")
    (root / "PLAN.md").write_text(text or build_plan("an Angular gallery", steps, RULES, [], "m", "2026-12-17"), encoding="utf-8")
    if angular:
        (root / "package.json").write_text(json.dumps({"scripts": {"build": "ng build"}, "dependencies": {"@angular/core": "^19.2.0"}}), encoding="utf-8")
        (root / "src/app").mkdir(parents=True, exist_ok=True)
    replies = list(files)

    def answer(props, prompt):
        assert set(props) == {"content"}
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        return reply if isinstance(reply, BaseException) else {"content": reply}

    model = Model(answer=answer)
    app, out = make_app(root, model, answers=["y"] * 30 if answers is None else answers, auto_approve_edits=auto)
    shell = shell or Shell()
    app.tools._shell_runner = shell
    return root, app, out, model, shell


def plan_of(root):
    return (root / "PLAN.md").read_text(encoding="utf-8")


# -- wording and reading the plan -------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "start", "Next step", "lets start step 4", "do step 4 of PLAN.md", "start with step 1", "start step 2 of the plan", "ok, continue with the next step",
    "analyze the project. follow the plan. lets start implementing", "proceed with the implementation",
    "start the coding, follow the plan for the implementation.", "execute the plan", "implement the plan",
])
def test_words_that_start_the_build(text):
    assert matches(text) and find_skill(text).name == "build"


@pytest.mark.parametrize("text", [
    "start the dev server", "what does step 2 do?", "don't start implementing", "continue", "go", "fix step 3", "how do I follow the plan?",
    "explain the plan", "add a login page", "before you start implementing, read app.ts", "the next step fails",
    "Do step 4 of PLAN.md now: create src/lib/a.ts",
])
def test_words_that_do_not(text):
    assert not matches(text)


def test_without_a_plan_the_words_are_a_normal_message(tmp_path: Path):
    app, _ = make_app(tmp_path, model := Model([]))
    from picocoder.llm import ChatResult
    model.results.append(ChatResult(content="ok"))
    app.submit("start implementing")
    assert len(model.calls) == 1
    app, out = make_app(tmp_path, Model([]))
    app.handle_command("/build")
    assert "There is no PLAN.md" in out.getvalue()


def test_a_written_plan_is_read_back_the_same():
    steps = [
        create_angular(Path("C:/x/shop")), MODEL_STEP,
        Step("Change things", ["Do a", "Do b"], changes=["src/a.ts", "src/b.ts"], commands=["npm install uuid", "npm test"], check="Looks `good`",
             watch_out=["1. not an action"], check_first=["something"], unsafe=["bad"]),
    ]
    read = parse_plan(build_plan("x", steps, RULES, ["a.md"], "m", "d"))
    for before, after in zip(steps, read, strict=True):
        assert (before.title, before.actions, before.files, before.changes, before.commands, before.check) == (
            after.step.title, after.step.actions, after.step.files, after.step.changes, after.step.commands, after.step.check)
    assert [s.number for s in read] == [1, 2, 3] and not any(s.done for s in read)
    assert parse_plan("# Other plan\n1. Do this\n") == []


# -- a good run ------------------------------------------------------------------------------------------------------

def test_all_steps_run_and_are_marked(tmp_path: Path):
    second = Step("Add a list", ["Create the list"], ["src/app/list.ts"], commands=["npm install uuid"])
    root, app, out, model, shell = project(tmp_path, [MODEL_STEP, second], [GOOD, "export const list = [];"])
    assert app.submit("lets start implementing")
    assert (root / "src/app/image.model.ts").read_text(encoding="utf-8") == GOOD + "\n" and plan_of(root).count("### [x]") == 2
    assert shell.ran == ["npm run build", "npm install uuid", "npm run build"]
    assert "Finished: step 1, 2." in out.getvalue() and "Files changed" in out.getvalue()
    prompt = model.json_calls[1][1]
    assert "signed in users see their own images" in prompt and "src/app/image.model.ts" in prompt and "Write the new file src/app/list.ts" in prompt
    app.handle_command("/build")
    assert "Nothing left to do" in out.getvalue()


def test_one_step_and_the_next_open_one(tmp_path: Path):
    other = Step("Add a list", ["Create the list"], ["src/app/list.ts"])
    root, app, _, _, _ = project(tmp_path, [MODEL_STEP, other])
    app.handle_command("/build 2")
    assert "### [ ] 1." in plan_of(root) and "### [x] 2." in plan_of(root) and not (root / "src/app/image.model.ts").exists()
    app.submit("next step")
    assert "### [x] 1." in plan_of(root)


def test_the_build_is_asked_once_and_other_commands_each_time(tmp_path: Path):
    steps = [Step(f"Add {n}", ["x"], [f"src/app/{n}.ts"], commands=[f"npm install {n}"]) for n in ("one", "two")]
    root, app, out, _, shell = project(tmp_path, steps, ["export const a = 1;"])
    asked = []
    app.safety.ask = lambda q: asked.append(q) or "y"
    app.handle_command("/build")
    assert len(shell.ran) == 4 and len(asked) == 3


def test_code_model_is_used_and_a_weak_one_is_pointed_out(tmp_path: Path):
    root, app, out, model, _ = project(tmp_path, [MODEL_STEP])
    model.models.append("qwen2.5-coder:3b")
    app.config.models["code"] = "qwen2.5-coder:3b"
    app.handle_command("/build")
    assert model.json_calls[0][0] == "qwen2.5-coder:3b" and "better at repairing" in out.getvalue()


# -- reasons to stop -----------------------------------------------------------------------------------------------------

def stopped(out, root):
    return "Stopped at step 1" in out.getvalue() and "### [x]" not in plan_of(root)


def test_unsafe_step_is_refused_before_anything_runs(tmp_path: Path):
    bad = Step("Add S3", ["Set AWS_SECRET_ACCESS_KEY in the service"], ["src/app/s3.ts"], commands=["npm install uuid"])
    root, app, out, model, shell = project(tmp_path, [bad, MODEL_STEP])
    app.handle_command("/build")
    assert stopped(out, root) and "not safe" in out.getvalue() and shell.ran == [] and model.json_calls == []


def test_unsafe_file_is_never_saved(tmp_path: Path):
    root, app, out, model, _ = project(tmp_path, [MODEL_STEP], ["const c = { secretAccessKey: 'x' };"])
    app.handle_command("/build")
    assert stopped(out, root) and not (root / "src/app/image.model.ts").exists() and len(model.json_calls) == 2
    assert "Your last try was not used" in model.json_calls[1][1]


def test_step_that_does_not_fit_the_folder(tmp_path: Path):
    step = Step("Look", ["Read package.json", "Read angular.json"], commands=["npm list"])
    root, app, out, _, shell = project(tmp_path, [step], angular=False)
    app.handle_command("/build")
    assert stopped(out, root) and "`package.json` does not exist" in out.getvalue() and shell.ran == []


@pytest.mark.parametrize("answers, why", [([], "you refused `npm install uuid`"), (["y"], "you refused `npm run build`")])
def test_refused_command_stops(tmp_path: Path, answers, why):
    step = Step("Add", ["x"], ["src/app/image.model.ts"], commands=["npm install uuid"])
    root, app, out, _, _ = project(tmp_path, [step], answers=answers)
    app.handle_command("/build")
    assert stopped(out, root) and why in out.getvalue()


def test_refused_file_and_failed_command_stop(tmp_path: Path):
    root, app, out, _, _ = project(tmp_path, [MODEL_STEP], answers=["n"], auto=False)
    app.handle_command("/build")
    assert stopped(out, root) and "you refused to save" in out.getvalue()
    step = Step("Add", ["x"], ["src/app/b.ts"], commands=["npm install uuid"])
    root, app, out, model, _ = project(tmp_path, [step], shell=Shell({"install": (1, "no network")}))
    app.handle_command("/build")
    assert stopped(out, root) and "failed with exit code 1" in out.getvalue() and "no network" in out.getvalue() and model.json_calls == []


def test_ctrl_c_keeps_the_finished_steps(tmp_path: Path):
    other = Step("Add a list", ["Create the list"], ["src/app/list.ts"])
    root, app, out, _, _ = project(tmp_path, [MODEL_STEP, other], [GOOD, KeyboardInterrupt()])
    app.handle_command("/build")
    assert "Stopped at step 2 by you" in out.getvalue() and "### [x] 1." in plan_of(root) and "### [ ] 2." in plan_of(root)


# -- build errors -----------------------------------------------------------------------------------------------------------

ERROR = "src/app/image.model.ts:2:3 - error TS1005: ';' expected."


def test_build_errors_are_repaired(tmp_path: Path):
    shell = Shell({"build": [(1, f"{ERROR}\n{ERROR.replace('2:3', '9:1')}"), (1, ERROR), (0, "")]})
    root, app, out, model, _ = project(tmp_path, [MODEL_STEP], ["bad 1", "bad 2", GOOD], shell=shell)
    app.handle_command("/build")
    assert "### [x] 1." in plan_of(root) and (root / "src/app/image.model.ts").read_text(encoding="utf-8") == GOOD + "\n"
    assert "line 2: error TS1005: ';' expected." in model.json_calls[1][1] and "bad 1" in model.json_calls[1][1]


@pytest.mark.parametrize("files, results, why, tries", [
    (["same"], [(1, ERROR)], "It is the same file", 3),
    (["a", "b", "c"], [(1, ERROR)] * 2, "could not repair it (errors left: 1)", 2),
    (["a"], [(1, ERROR.replace("image.model", "other"))], "not in files that I wrote", 1),
    (["a"], [(1, "npm ERR! something")], "not in files that I wrote", 1),
])
def test_repairs_stop_when_they_do_not_help(tmp_path: Path, files, results, why, tries):
    root, app, out, model, _ = project(tmp_path, [MODEL_STEP], files, shell=Shell({"build": results}))
    app.handle_command("/build")
    text = re.sub(r"\s+", " ", out.getvalue())
    assert stopped(out, root) and why in text and len(model.json_calls) == tries


def test_errors_are_read_from_real_formats(tmp_path: Path):
    output = (
        "\x1b[96msrc/app/a.ts\x1b[0m:\x1b[93m3\x1b[0m:\x1b[93m5\x1b[0m - \x1b[91merror\x1b[0m TS2339: Property 'x' does not exist.\n"
        "../src/app/d.ts:2:1 - error NG1: bad\n../src/app/d.ts:3:1 - warning NG8103: unused\n"
        f"{tmp_path.as_posix()}/src/app/c.ts(1,2): error TS1: no\n"
    )
    errors = build_errors(output, tmp_path)
    assert errors["src/app/a.ts"] == ["line 3: error TS2339: Property 'x' does not exist."] and errors["src/app/c.ts"] == ["line 1: error TS1: no"]
    assert errors["src/app/d.ts"] == ["line 2: error NG1: bad"]


# -- files ---------------------------------------------------------------------------------------------------------------------

def test_changed_file_must_keep_its_parts(tmp_path: Path):
    root, app, out, model, _ = project(tmp_path, [Step("Change", ["Add b"], changes=["src/app/a.ts"])], ["export const b = 2;", "export const a = 1;\nexport const b = 2;"])
    (root / "src/app/a.ts").write_text("export const a = 1;\n", encoding="utf-8")
    app.handle_command("/build")
    assert "It lost a from the file" in model.json_calls[1][1] and "### [x]" in plan_of(root)
    app.handle_command("/undo")
    assert (root / "src/app/a.ts").read_text(encoding="utf-8") == "export const a = 1;\n"


def test_long_files_are_left_to_the_user_but_the_start_page_is_replaced(tmp_path: Path):
    step = Step("Change", ["x"], changes=["src/app/app.component.html"])
    root, app, out, model, _ = project(tmp_path, [step], ["<h1>Gallery</h1>"])
    page = root / "src/app/app.component.html"
    page.write_text("<p>line</p>\n" * 300, encoding="utf-8")
    app.handle_command("/build")
    assert stopped(out, root) and "has 300 lines" in out.getvalue() and model.json_calls == []
    page.write_text("<!-- The content below is only a placeholder -->\n" + "<p>line</p>\n" * 300, encoding="utf-8")
    app.handle_command("/build")
    assert page.read_text(encoding="utf-8") == "<h1>Gallery</h1>\n"


def test_missing_style_file_is_added(tmp_path: Path):
    code = "@Component({ selector: 'a', template: '', styleUrl: './g.component.css' })\nexport class G {}"
    root, app, _, _, _ = project(tmp_path, [Step("Add", ["x"], ["src/app/g.component.ts"])], [code])
    app.handle_command("/build")
    assert (root / "src/app/g.component.css").exists()


def test_env_files_only_get_names(tmp_path: Path):
    step = Step("Settings", ["Set COGNITO_POOL_ID and API_URL"], [".env.local", "src/app/a.ts"])
    root, app, out, _, _ = project(tmp_path, [step], ["export const a = 1;"])
    app.handle_command("/build")
    assert (root / ".env.example").read_text(encoding="utf-8") == "COGNITO_POOL_ID=\nAPI_URL=\n" and not (root / ".env.local").exists()
    assert "Create .env.local yourself" in out.getvalue()


@pytest.mark.parametrize("content, why", [
    ("export class A {\n  // ... existing code\n}", "placeholder"), ("", "too long or empty"), ("// rest of the code here", "placeholder"),
])
def test_unusable_files_are_asked_again(tmp_path: Path, content, why):
    root, app, out, model, _ = project(tmp_path, [MODEL_STEP], [content, GOOD])
    app.handle_command("/build")
    assert why in model.json_calls[1][1] and "### [x]" in plan_of(root)


# -- commands --------------------------------------------------------------------------------------------------------------------

def test_commands_that_never_end_or_are_done_are_skipped(tmp_path: Path):
    step = Step("Run", ["x"], ["src/app/a.ts"], commands=["ng serve", "npx -y @angular/cli@19 serve", "npx -y @angular/cli@19 build --configuration=production", "ng build", "npm install uuid", "npm test", "mkdir src"])
    root, app, out, _, shell = project(tmp_path, [step], ["export const a = 1;"])
    (root / "package.json").write_text(json.dumps({"scripts": {"build": "ng build"}, "dependencies": {"uuid": "1"}}), encoding="utf-8")
    (root / "node_modules/uuid").mkdir(parents=True)
    (root / "angular.json").write_text("{}", encoding="utf-8")
    app.handle_command("/build")
    assert shell.ran == ["npm run build", "npx ng test --watch=false --browsers=ChromeHeadless"] and "runs until you stop it" in out.getvalue()


def test_commands_for_the_user_and_generators(tmp_path: Path):
    step = Step("Add", ["x"], ["src/app/a.service.ts"], commands=["aws configure", "ng generate service a", "git push"])
    root, app, out, _, shell = project(tmp_path, [step], ["export class A {}"])
    app.handle_command("/build")
    assert shell.ran == ["npm run build"] and "Run `aws configure` yourself" in out.getvalue() and "### [x] 1." in plan_of(root)


def test_creating_the_project_again_is_skipped_or_completed(tmp_path: Path):
    root, app, _, _, shell = project(tmp_path, [create_angular(tmp_path / "shop")])
    (root / "angular.json").write_text("{}", encoding="utf-8")
    app.handle_command("/build")
    assert shell.ran == ["npm install", "npm run build"] and "### [x] 1." in plan_of(root)


def test_cloud_commands_are_labelled_and_come_last(tmp_path: Path):
    step = Step("Deploy", ["x"], ["src/app/a.ts"], commands=["aws s3 sync dist/ s3://my-website"])
    root, app, out, _, shell = project(tmp_path, [step], ["export const a = 1;"])
    app.handle_command("/build")
    assert shell.ran[-1].startswith("aws s3 sync") and "cost money" in out.getvalue()


def test_step_without_files_or_commands_is_for_the_user(tmp_path: Path):
    root, app, out, _, _ = project(tmp_path, [Step("Open the AWS console", ["Create a user pool"]), MODEL_STEP])
    app.handle_command("/build")
    assert "For you to do:\n- Step 1: Open the AWS console" in out.getvalue() and "### [ ] 1." in plan_of(root) and "### [x] 2." in plan_of(root)


def test_commit_is_offered_per_step(tmp_path: Path):
    root, app, out, _, shell = project(tmp_path, [MODEL_STEP, Step("Add it's list", ["x"], ["src/app/list.ts"])], answers=["y", "n", "y"])
    (root / ".git").mkdir()
    app.handle_command("/build")
    assert shell.ran[-1] == "git add -- 'src/app/list.ts'; git commit -m 'Step 2: Add it''s list' -- 'src/app/list.ts'"
    assert len(shell.ran) == 3 and "Not committed." in out.getvalue()


def test_npm_runs_where_windows_blocks_scripts(tmp_path: Path, monkeypatch):
    from picocoder import tools
    for name in ("npm.cmd", "npm.ps1", "only.cmd"):
        (tmp_path / name).write_text("", encoding="utf-8")
    monkeypatch.setattr(tools.shutil, "which", lambda n: str(tmp_path / n) if (tmp_path / n).exists() else None)
    assert tools.use_cmd_files("npm install npm; if ($x) { npm run build }; only a") == "npm.cmd install npm; if ($x) { npm.cmd run build }; only a"
    assert tools.use_cmd_files("git commit -m 'npm'") == "git commit -m 'npm'"


def test_example_values_are_pointed_out(tmp_path: Path):
    root, app, out, _, _ = project(tmp_path, [Step("Config", ["x"], ["src/app/aws.config.ts"])], ["export const pool = 'us-east-1_example';"])
    app.handle_command("/build")
    assert "Put your own values in src/app/aws.config.ts" in out.getvalue() and "### [x]" in plan_of(root)


def test_a_file_from_a_stopped_run_is_kept_and_checked(tmp_path: Path):
    step = Step("Add", ["x"], ["src/app/a.service.ts"], commands=["ng generate service a"])
    root, app, out, model, shell = project(tmp_path, [step], ["export class A {}"])
    (root / "src/app/a.service.ts").write_text("export class Mine {}\n", encoding="utf-8")
    app.handle_command("/build")
    assert shell.ran == ["npm run build"] and "I write the listed files myself" in out.getvalue()
    assert "Mine" in (root / "src/app/a.service.ts").read_text(encoding="utf-8") and "### [x] 1." in plan_of(root)


def test_a_repair_that_makes_it_worse_is_taken_back(tmp_path: Path):
    shell = Shell({"build": [(1, ERROR), (1, f"{ERROR}\n{ERROR.replace('2:3', '9:1')}")]})
    root, app, out, _, _ = project(tmp_path, [MODEL_STEP], ["export class First {}", "export class Second {}"], shell=shell)
    app.handle_command("/build")
    assert "First" in (root / "src/app/image.model.ts").read_text(encoding="utf-8") and "made it worse" in out.getvalue() and "### [ ] 1." in plan_of(root)


def test_other_errors_mean_progress(tmp_path: Path):
    shell = Shell({"build": [(1, ERROR), (1, ERROR.replace("TS1005", "TS2339")), (0, "")]})
    root, app, *_ = project(tmp_path, [MODEL_STEP], ["a", "b", GOOD], shell=shell)
    app.handle_command("/build")
    assert "### [x] 1." in plan_of(root)


@pytest.mark.parametrize("bad, hint", [
    ("export const id = process.env['POOL'];", "has no process.env"), ("export const id = import.meta.env.POOL;", "has no process.env"),
    ("import { Amplify, Auth } from 'aws-amplify';", "no Auth and no Storage"), ("const u = Amplify.Auth.current();", "no Auth and no Storage"),
])
def test_known_wrong_code_is_asked_again(tmp_path: Path, bad, hint):
    root, app, out, model, _ = project(tmp_path, [MODEL_STEP], [bad, GOOD])
    app.handle_command("/build")
    assert hint in model.json_calls[1][1] and (root / "src/app/image.model.ts").read_text(encoding="utf-8") == GOOD + "\n"


def test_forgotten_package_is_installed_but_no_unknown_one(tmp_path: Path):
    code = "import { Amplify } from 'aws-amplify';\nimport { getUrl } from 'aws-amplify/storage';\nimport x from 'odd-name';\nimport { a } from './a';"
    root, app, out, _, shell = project(tmp_path, [MODEL_STEP], [code])
    app.handle_command("/build")
    assert shell.ran == ["npm install aws-amplify", "npm run build"]


def test_installed_package_is_in_the_commit(tmp_path: Path):
    root, app, out, _, shell = project(tmp_path, [MODEL_STEP], ["import { Amplify } from 'aws-amplify';"])
    (root / ".git").mkdir()
    app.handle_command("/build")
    assert "package.json" in shell.ran[-1] and shell.ran[-1].startswith("git add")


def test_command_that_writes_code_is_skipped(tmp_path: Path):
    step = Step("Add", ["x"], ["src/app/a.ts"], commands=["cat > src/app/a.ts << 'EOF' export class A {} EOF"])
    root, app, out, _, shell = project(tmp_path, [step], ["export class A {}"])
    app.handle_command("/build")
    assert shell.ran == ["npm run build"] and "### [x] 1." in plan_of(root)


# -- repairs with line numbers, real declarations and a hand-off ---------------------------------------------------------

STOP = ".picocoder/build-stop.md"
UPLOAD = "import { uploadData } from 'aws-amplify/storage';\nexport const p = uploadData({ path: 'a', data: 'b' }).path;"
PATH_ERROR = "src/app/image.model.ts:2:45 - error TS2339: Property 'path' does not exist on type 'UploadDataWithPathOutput'."


def test_repair_prompt_has_line_numbers_and_real_declarations(tmp_path: Path):
    from tests.test_type_facts import amplify
    shell = Shell({"build": [(1, PATH_ERROR), (0, "")]})
    root, app, out, model, _ = project(tmp_path, [MODEL_STEP], [UPLOAD, GOOD], shell=shell)
    amplify(root)
    app.handle_command("/build")
    prompt = model.json_calls[1][1]
    assert "L1: import { uploadData }" in prompt and "L2*: export const p" in prompt and "without the line numbers" in prompt
    assert "Real declarations from the installed type files" in prompt and "path: string;" in prompt
    assert prompt.index("Real declarations") < prompt.index("The file src/app/image.model.ts now")
    assert "Gave the model the real declarations of UploadDataWithPathOutput" in out.getvalue() and "### [x] 1." in plan_of(root)


def test_copied_line_numbers_are_removed_or_asked_again(tmp_path: Path):
    shell = Shell({"build": [(1, ERROR), (0, "")]})
    numbered = "L1: export interface Image {\nL2*:   id: string;\nL3: }"
    root, app, _, _, _ = project(tmp_path, [MODEL_STEP], ["bad", numbered], shell=shell)
    app.handle_command("/build")
    assert (root / "src/app/image.model.ts").read_text(encoding="utf-8") == GOOD + "\n"
    shell = Shell({"build": [(1, ERROR), (0, "")]})
    (tmp_path / "two").mkdir()
    root, app, _, model, _ = project(tmp_path / "two", [MODEL_STEP], ["bad", "export interface Image {\nL2: id: string;\n}", GOOD], shell=shell)
    app.handle_command("/build")
    assert "Do not copy the line numbers" in model.json_calls[2][1] and (root / "src/app/image.model.ts").read_text(encoding="utf-8") == GOOD + "\n"


def test_a_stop_writes_a_hand_off_and_a_good_build_removes_it(tmp_path: Path):
    from tests.test_type_facts import amplify
    root, app, out, _, _ = project(tmp_path, [MODEL_STEP], [UPLOAD, UPLOAD.replace("'a'", "'c'")], shell=Shell({"build": [(1, PATH_ERROR)] * 3}))
    amplify(root)
    app.handle_command("/build")
    text = re.sub(r"\s+", " ", out.getvalue())
    assert stopped(out, root) and "could not repair it (errors left: 1)" in text and f"Details: {STOP}" in text
    assert "Errors left:" in out.getvalue() and "L2*: export const p" in out.getvalue()
    hand_off = (root / STOP).read_text(encoding="utf-8")
    assert "# /build stopped: Create the image model" in hand_off and "Errors per try: 1 -> 1" in hand_off
    assert "### src/app/image.model.ts, line 2: error TS2339" in hand_off and "L1: import" in hand_off and "L2*: export const p" in hand_off
    assert "Real declaration (@aws-amplify/storage: outputs.d.ts):" in hand_off and "path: string;" in hand_off and "run `/build` again" in hand_off
    app.tools._shell_runner = Shell()
    app.handle_command("/build")
    assert "### [x] 1." in plan_of(root) and not (root / STOP).exists()


def test_a_hand_off_after_a_worse_repair_shows_the_restored_errors(tmp_path: Path):
    shell = Shell({"build": [(1, ERROR), (1, f"{ERROR}\n{ERROR.replace('2:3', '9:1')}")]})
    root, app, out, _, _ = project(tmp_path, [MODEL_STEP], ["export class First {}", "export class Second {}"], shell=shell)
    app.handle_command("/build")
    hand_off = (root / STOP).read_text(encoding="utf-8")
    assert "Errors per try: 1 -> 2 (the last repair made it worse and was taken back)" in hand_off and "line 9" not in hand_off


def test_no_hand_off_when_the_errors_are_not_mine(tmp_path: Path):
    root, app, out, _, _ = project(tmp_path, [MODEL_STEP], ["a"], shell=Shell({"build": [(1, ERROR.replace("image.model", "other"))]}))
    app.handle_command("/build")
    assert stopped(out, root) and not (root / STOP).exists()


@pytest.mark.parametrize("counts, repairs", [
    ([3, 2, 1, 0], 3),  # fewer each time: a third repair
    ([4, 3, 2, 1], 3),  # and never a fourth
    ([3, 3, 2], 2), ([3, 2, 2], 2),  # not fewer each time
])
def test_third_repair_only_while_errors_go_down(tmp_path: Path, counts, repairs):
    def output(i, n):
        return "\n".join(ERROR.replace("2:3", f"{line}:1").replace("TS1005", f"TS{i}00") for line in range(1, n + 1))
    shell = Shell({"build": [(1 if n else 0, output(i, n)) for i, n in enumerate(counts, 1)]})
    root, app, out, model, _ = project(tmp_path, [MODEL_STEP], ["a", "b", "c", "d", "e"], shell=shell)
    app.handle_command("/build")
    assert len(model.json_calls) == 1 + repairs
    assert ("### [x] 1." in plan_of(root)) == (counts[-1] == 0)
