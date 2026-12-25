"""Checks of plan steps: commands, packages, files, decisions, and the one rewrite."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import httpx
import pytest

from picocoder.llm import OllamaError
from picocoder.skills.plan import Step
from picocoder.skills.plan_checks import (
    AwsCommands, Package, PackageLookup, PlanChecker, decision_conflicts, listed_packages, packages_in, tidy_command,
)
from tests.test_long_work import Model, make_app

REAL = {"/react", "/@angular/cli", "/@angular/cli/19.2.25", "/create-vite", "/simple/httpx/", "/simple/flask/"}


class Registry(PackageLookup):
    """npm and PyPI that know only the packages in REAL."""

    def __init__(self, answer=None):
        self.asked = []

        def handle(request):
            self.asked.append(request.url.path)
            if isinstance(answer, Exception):
                raise answer
            return httpx.Response(answer or (200 if request.url.path.removesuffix("/latest") in REAL else 404))

        super().__init__(httpx.Client(transport=httpx.MockTransport(handle)))


@pytest.fixture
def aws(tmp_path_factory) -> AwsCommands:
    path = tmp_path_factory.mktemp("aws") / "ac.index"
    db = sqlite3.connect(path)
    db.execute("create table command_table (command text, parent text)")
    db.executemany("insert into command_table values (?, ?)", [("s3api", "aws"), ("create-bucket", "aws.s3api"), ("sts", "aws"), ("s3", "aws"), ("mb", "aws.s3")])
    db.commit()
    db.close()
    return AwsCommands(path)


@pytest.fixture
def checker(tmp_path, aws):
    def make(decisions=(), lookup=None):
        return PlanChecker(tmp_path, decisions, lookup or Registry(), aws)
    return make


def problems(checker, *commands, **kw) -> str:
    return "\n".join(checker.check(Step("x", commands=list(commands), **kw)).problems)


# -- commands ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("command, part", [
    ("npm instal react", "`npm instal` does not exist"),
    ("ng generate compnent login", "`ng generate compnent` does not exist"),
    ("git comit -m x", "`git comit` does not exist"),
    ("python -m pip instal x", "`pip instal` does not exist"),
    ("aws s3api bucket create --bucket b", "`aws s3api bucket` does not exist"),
    ("aws s3bucket ls", "`aws s3bucket` does not exist"),
    ("aws s3api mb s3://x", "Did you mean `aws s3 mb`?"),
    ("aws s3api bucket create", "Did you mean `aws s3api create-bucket`?"),
    ("aws s3api create-buckets", "Did you mean `aws s3api create-bucket`?"),
    ("npm instal react", "Did you mean `npm install`?"),
    ("Get-Content a.sql | Set-Content a.sql -Force", "writes a file with a command"),
    ("echo 'const a = 1' > a.js", "writes a file with a command"),
    ("sqlite3 a.db < schema.sql", "does not support `<`"),
    ("New-: 1. Create the schema", "is not a command"),
    ("cd my:gallery", "not a valid folder path"),
    ("touch a.js", "not a Windows PowerShell command"),
    ("open http://localhost:4200", "not a Windows PowerShell command"),
    ("npm run generate thing", "no script `generate`"),
    ("aws s3api create-bucket --x ...", "is cut off"),
])
def test_wrong_commands_are_found(checker, command, part):
    assert part in problems(checker(), command)


@pytest.mark.parametrize("command", [
    "npm run build", "npm --version", "ng g c login", "ng generate @angular/material:nav menu", "git -C x status", "git status",
    "aws s3api create-bucket --bucket b", "aws --version", "cd C:\\work", "cd ..", "docker compose up", "Get-ChildItem -Recurse",
    "$x = 1", "# a comment", ".\\run.ps1", "", "python -m pytest -q", "echo done", "New-Item -ItemType Directory lib", "aws s3 mb s3://x > log.txt", "PORT=1 npm start",
])
def test_normal_commands_pass(checker, command):
    report = checker().check(Step("x", commands=[command]))
    assert report.problems == [] and report.notes == []


def test_commands_inside_sentences_are_checked(checker):
    assert "`touch`" in problems(checker(), actions=["Make it with `touch a.js`", "Change `src/a.ts` and `touch`"])


def test_unknown_tool_is_only_a_note_until_a_step_installs_it(checker):
    c = checker(lookup=Registry(200))
    step = Step("x", commands=["zzdeploy up"])
    assert c.check(step).problems == [] and "`zzdeploy` is not installed" in c.check(step).notes[0]
    c.learn(Step("y", commands=["npm install -g zzdeploy-cli"]))
    assert c.check(step).notes == []


def test_scripts_come_from_package_json_or_an_earlier_step(checker, tmp_path):
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"seed": "x"}}), encoding="utf-8")
    c = checker()
    assert problems(c, "npm run seed") == "" and "no script `build`" in problems(c, "npm run build")
    c.learn(Step("y", actions=["Add a build script to package.json"]))
    assert problems(c, "npm run build") == ""


def test_aws_without_the_cli_is_a_note(tmp_path):
    report = PlanChecker(tmp_path, [], Registry(), AwsCommands(tmp_path / "none")).check(Step("x", commands=["aws s3api nope"]))
    assert report.problems == [] and "AWS CLI is not installed" in report.notes[0]


def test_project_is_created_only_once(checker):
    c = checker()
    assert problems(c, "npm init -y") == ""
    c.learn(Step("a", commands=["npm init -y"]))
    assert "already has a package.json" in problems(c, "npm init -y")
    assert problems(c, "mkdir lambda", "cd lambda", "npm init -y") == ""
    assert problems(c, "ng new gallery") == ""
    c.learn(Step("b", commands=["ng new gallery"]))
    assert "Angular project already exists" in problems(c, "ng new gallery")


def test_tidy_command():
    assert tidy_command("$ cd a && npm init -y") == ["cd a", "npm init -y"]
    assert tidy_command('`git commit -m "a && b"`') == ['git commit -m "a && b"'] and tidy_command(" ") == []


# -- packages ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("command, expected", [
    ("npm install react@18 @angular/cli@19.2.25 -D", [Package("npm", "react"), Package("npm", "@angular/cli", "19.2.25")]),
    ("npm i ./local ../x git+https://a.b/c user/repo file:x --prefix app", []),
    ("npm install", []), ("npm uninstall react", []), ("npm install secret --registry https://npm.company.example", []),
    ("npm create vite@latest my-app", [Package("npm", "create-vite")]), ("npm init -y", []),
    ("npm init @scope", [Package("npm", "@scope/create")]), ("npm create @scope/app", [Package("npm", "@scope/create-app")]),
    ("npx -y cowsay hi", [Package("npm", "cowsay", from_npx=True)]), ("npx -p a b", []),
    ("ng add @angular/material", [Package("npm", "@angular/material")]),
    ("py -3.11 -m pip install httpx==0.27.0 'flask[async]>=2' -r requirements.txt -e .", [Package("PyPI", "httpx", "0.27.0"), Package("PyPI", "flask")]),
    ("pip install --index-url https://x.example secret", []), ("pip install dist/a-1.0.whl", []),
])
def test_packages_in(command, expected):
    assert packages_in(command) == expected


def test_packages_are_looked_up_once_and_only_by_name(checker):
    registry = Registry()
    c = checker(lookup=registry)
    found = problems(c, "npm install react no-such-pkg", "npm install react", "npm install @angular/cli@99.0.0", "pip install httpx nope")
    assert "npm package `no-such-pkg` does not exist" in found and "`@angular/cli` has no version 99.0.0" in found
    assert "PyPI package `nope` does not exist" in found and "`react`" not in found and "`httpx`" not in found
    assert registry.asked.count("/react/latest") == 1


def test_names_the_project_lists_are_not_sent(checker, tmp_path):
    (tmp_path / "package.json").write_text('{"dependencies": {"@company/private": "1"}, "scripts": []}', encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("inhouse==1\n# x\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('dependencies = ["other-inhouse>=1"]', encoding="utf-8")
    registry = Registry()
    assert problems(checker(lookup=registry), "npm install @company/private", "pip install inhouse other-inhouse") == ""
    assert registry.asked == []


@pytest.mark.parametrize("text", ["not json", "[]", '{"dependencies": 3}'])
def test_broken_package_json_is_ignored(tmp_path, text):
    (tmp_path / "package.json").write_text(text, encoding="utf-8")
    assert listed_packages(tmp_path) == set()
    PlanChecker(tmp_path, [], Registry())


def test_without_internet_names_are_marked_and_asked_only_once(checker):
    registry = Registry(httpx.ConnectTimeout("slow"))
    report = checker(lookup=registry).check(Step("x", commands=["npm install a b c"]))
    assert report.problems == [] and len(report.notes) == 3 and "npm gave no answer" in report.notes[0] and len(registry.asked) == 1


def test_other_answers_are_not_a_verdict(checker):
    registry = Registry(503)
    assert checker(lookup=registry).check(Step("x", commands=["npm install a b"])).problems == [] and len(registry.asked) == 2


def test_npx_name_may_come_from_another_package(checker):
    report = checker().check(Step("x", commands=["npx cdk deploy"]))
    assert report.problems == [] and "another package may provide it" in report.notes[0]


# -- decisions ---------------------------------------------------------------------------------------------

DECISIONS = ["- login: Amazon Cognito", "- database: MySQL, not PostgreSQL", "- frontend framework: Angular 19",
             "- where the app is hosted: AWS Amplify", "- what is excluded: Auth0 login, comments"]


@pytest.mark.parametrize("text, name", [
    ("Set up Firebase Auth", "Firebase Authentication"), ("npm install pg and PostgreSQL", "PostgreSQL"), ("Use MongoDB", "MongoDB"),
    ("Add a useEffect hook", "React"), ("src/App.jsx", "React"), ("npm install react-dropzone", "React"), ("Deploy to Vercel", "Vercel"),
    ("Add Auth0", "Auth0"),
])
def test_conflicts_with_decisions(text, name):
    found = decision_conflicts(DECISIONS, text)
    assert len(found) == 1 and found[0].startswith(f"It uses {name}, but the decision is")


@pytest.mark.parametrize("text", [
    "Create a Cognito user pool", "Use MySQL instead of MongoDB", "Do not use Firebase Auth", "React to errors quickly", "react to clicks",
    "Install aws-amplify", "Store images in S3", "ng new gallery", "Migrate from PostgreSQL",
])
def test_no_conflict(text):
    assert decision_conflicts(DECISIONS, text) == []


def test_decisions_that_allow_two_or_say_nothing():
    assert decision_conflicts(["- database: MySQL or SQLite"], "Use SQLite") == []
    assert decision_conflicts(["- colors: blue"], "Use React and MongoDB") == decision_conflicts([], "Use Vue") == []
    assert decision_conflicts(["- login: firebase"], "Use Cognito") and not decision_conflicts(["- login: firebase"], "Use Firebase Auth")


# -- files -------------------------------------------------------------------------------------------------

def test_files(checker, tmp_path):
    (tmp_path / "app.py").write_text("x", encoding="utf-8")
    c = checker()
    assert problems(c, changes=["app.py", ".\\app.py", "src/"], files=["src/new.py"]) == ""
    assert "`src/new.py` does not exist" in problems(c, changes=["src/new.py"])
    assert "`app.py` already exists" in problems(c, files=["app.py"])
    for bad in ("../x.py", "C:/x.py", "/etc/x.conf", "~/.aws/config"):
        assert "outside the project folder" in problems(c, files=[bad])
    assert "not the path of one file" in problems(c, files=["s3://bucket/a.txt"])
    report = c.check(Step("x", changes=["todo.db"], commands=["python make.py todo.db"]))
    assert report.problems == [] and "a command of this step may" in report.notes[0]
    c.learn(Step("a", files=["src/new.py"]))
    assert problems(c, changes=["src/New.py"]) == ""
    step = Step("b", files=["src/new.py", "b.py"], changes=["b.py"])
    c.sort_files(step)
    assert step.files == ["b.py"] and step.changes == ["src/new.py"]


def test_package_json_in_a_folder_made_by_the_step(checker):
    c = checker()
    assert problems(c, "mkdir lambda", "cd lambda", "npm init -y", changes=["lambda/package.json"]) == ""


def test_files_a_generator_makes(checker):
    c = checker()
    assert problems(c, "npm create vite@latest shop", changes=["shop/package.json"]) == ""
    c.learn(Step("a", commands=["ng new gallery --style=css", "cd gallery", "ng generate component albums/upload"]))
    ok = ["gallery/src/app/app.config.ts", "src/app/app.routes.ts", "angular.json", "gallery/src/app/albums/upload/upload.component.ts"]
    report = c.check(Step("b", changes=ok + ["src/app/app.module.ts"]))
    assert report.problems == ["`src/app/app.module.ts` does not exist, and no earlier step creates it."]  # gone since Angular 17


# -- in the plan skill -------------------------------------------------------------------------------------

def reply(title, commands=("git status",), actions=None, **kw):
    return {"actions": actions or [f"Do {title}"], "new_files": [], "changed_files": [], "commands": list(commands), "check": "ok", "watch_out": [], **kw}


def plan_with(tmp_path: Path, first, second):
    """Run /plan with three steps. Step 2 is answered with `first`, and its correction with `second`."""
    def answer(props, text):
        if "steps" in props:
            return {"steps": ["Create it", "Add login", "Test it"]}
        title = text.rsplit(": ", 1)[1]
        if title != "Add login":
            return reply(title)
        return second if "These parts were wrong" in text else first
    model = Model(answer=answer)
    app, out = make_app(tmp_path, model)
    app.handle_command("/plan a gallery")
    return (tmp_path / "PLAN.md").read_text(encoding="utf-8"), out.getvalue(), model


def test_step_with_a_problem_is_written_once_more(tmp_path):
    text, out, model = plan_with(tmp_path, reply("a", ["npm instal x"]), reply("b", ["git init"]))
    assert "git init" in text and "instal" not in text and "Check first" not in text and "written once more" in out
    assert len(model.json_calls) == 5 and "`npm instal` does not exist" in model.json_calls[3][1]
    assert '"commands": []' in model.json_calls[3][1]  # the wrong command is not shown as right
    assert "Commands they run: git status; git init" in model.json_calls[4][1]


@pytest.mark.parametrize("second", [None, reply("b", ["git comit"]), reply("b", ["git comit", "npm instal"])])
def test_what_stays_wrong_is_marked(tmp_path, second):
    text, out, model = plan_with(tmp_path, reply("a", ["npm instal x"]), second)
    assert "npm instal x" in text and "**Check first** (found by picocoder):" in text and "solve those points" in text
    assert 'under "Check first" in step 2' in out and len(model.json_calls) == 5


@pytest.mark.parametrize("error", [KeyboardInterrupt(), OllamaError("down")])
def test_stopping_a_rewrite_keeps_the_marked_first_version(tmp_path, error):
    text, _, _ = plan_with(tmp_path, reply("a", ["npm instal x"]), error)
    assert "npm instal x" in text and "`npm instal` does not exist" in text and text.count("_Not written yet.") == 1


def test_decisions_behind_the_length_limit_still_count(tmp_path):
    long_rules = "# Guide\n## Notes\n" + "- a working note that takes up room\n" * 60 + "## Decisions\n- login: Cognito\n"
    (tmp_path / "AGENTS.md").write_text(long_rules, encoding="utf-8")
    text, _, model = plan_with(tmp_path, reply("a", actions=["Set up Firebase Auth"]), reply("b", actions=["Set up Cognito"]))
    assert "## Decisions\n- login: Cognito" in text and "Firebase" not in text
    assert "Decisions:\n- login: Cognito" in model.json_calls[0][1]


def test_agents_md_counts_when_another_rules_file_is_used(tmp_path):
    (tmp_path / ".picocoderrules").write_text("- Be brief.", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("## Decisions\n- login: Cognito\n", encoding="utf-8")
    text, _, _ = plan_with(tmp_path, reply("a"), None)
    assert "- login: Cognito" in text


def test_step_prompt_fits_the_context(tmp_path):
    from picocoder.skills.plan import CHARS_PER_TOKEN, STEP_EXTRAS_CHARS, STEP_TOKENS, PlanRun

    (tmp_path / "AGENTS.md").write_text("- note note note\n" * 200 + "## Decisions\n" + "- topic: some choice\n" * 200, encoding="utf-8")
    for i in range(40):
        (tmp_path / f"m{i}.py").write_text("def a():\n    pass\n" * 9, encoding="utf-8")
    app, _ = make_app(tmp_path, Model())
    app.messages += [{"role": "user", "content": "word " * 300}] * 5
    text = PlanRun(app, "request " * 300).background()
    assert len(text) + STEP_EXTRAS_CHARS <= (4096 - STEP_TOKENS) * CHARS_PER_TOKEN and "What the user said" in text


def test_linux_script(checker):
    assert "is a Linux script" in problems(checker(), "./scripts/deploy.sh")


def test_invented_package_gets_the_real_name(tmp_path):
    lookup = PackageLookup()
    lookup.exists = lambda registry, name, version="": name == "aws-amplify"
    found = PlanChecker(tmp_path, [], lookup).check(Step("a", ["x"], commands=["npm install aws-cognito-sdk"])).problems
    assert found == ["The npm package `aws-cognito-sdk` does not exist. Use `aws-amplify`."]


def test_file_that_the_step_creates_is_new(checker):
    c = checker()
    step = Step("a", ["Create src/app/a.ts", "Open src/app/b.ts"], changes=["src/app/a.ts", "src/app/b.ts"])
    c.sort_files(step)
    assert step.files == ["src/app/a.ts"] and step.changes == ["src/app/b.ts"]


def test_cat_that_writes_code(checker):
    assert problems(checker(), "cat > src/a.ts << 'EOF' export class A {} EOF") and not problems(checker(), "cat README.md")
