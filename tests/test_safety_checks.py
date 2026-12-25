"""Dangers in a plan that code must find, and the plan for a folder that has no project yet."""

from __future__ import annotations

from pathlib import Path

import pytest

from picocoder.skills.plan import Step, create_angular, has_code, start_empty
from picocoder.skills.plan_checks import PackageLookup, PlanChecker
from picocoder.skills.safety_checks import SafetyCheck, facts
from tests.test_long_work import Model, make_app

APP = "Project: an Angular gallery\n- who may view images: user signed in can view their own uploaded image"


@pytest.mark.parametrize("action", [
    "Configure the service to use environment variables for AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_REGION from .env.local.",
    "Create the S3 client with accessKeyId and the secret from environment.ts",
    "Add a method getImageUrl that constructs the secure public URL for the user's image.",
    "Make the image bucket public so images load", "Set the object ACL: public-read",
    'Attach a policy with "Action": "*"', "Attach AmazonS3FullAccess to the role",
    "Use the key AKIAABCDEFGHIJKLMNOP",
])
def test_dangers_in_a_step(action):
    assert SafetyCheck(APP).step(Step("x", [action]))


@pytest.mark.parametrize("action", [
    "Never put AWS_SECRET_ACCESS_KEY in the app", "Block public access on the image bucket", "Do not make images public",
    "Configure AWS credentials using GitHub Secrets (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)",
    "Create a Lambda function that reads its credentials from its role", "Create a public method named upload",
    "Upload dist/ to the website bucket with public-read", "Put the logo in public/logo.png", "Add a login page for signed-in users",
    "Use a Cognito identity pool for short-lived credentials",
])
def test_normal_steps_pass(action):
    assert SafetyCheck(APP).step(Step("x", [action])) == []


def test_commands_are_checked_even_with_a_negative_word():
    assert SafetyCheck(APP).step(Step("x", ["a"], commands=["aws s3api delete-public-access-block --bucket photos"]))
    assert SafetyCheck(APP).step(Step("x", ["a"], commands=["aws s3api put-object-acl --acl public-read --bucket photos --no-cli-pager"]))


def test_public_data_is_fine_when_nothing_is_private():
    assert SafetyCheck("Project: an Angular blog").step(Step("x", ["Show the public images"])) == []
    assert SafetyCheck("Project: a Python script").step(Step("x", ["Read AWS_SECRET_ACCESS_KEY from the environment"])) == []


def test_dangers_in_a_file():
    check = SafetyCheck(APP)
    assert "browser" in check.file("src/app/s3.service.ts", "new S3Client({ credentials: { accessKeyId: env.id, secretAccessKey: env.key } })")
    assert "real key" in check.file("notes.md", "AKIAABCDEFGHIJKLMNOP") and "real key" in check.file(".env.example", "API_KEY=a8f7d6c5b4a39281")
    assert "every action" in check.file("infra/policy.json", '{"Action": "*", "Resource": "*"}')
    for path, ok in ((".env.example", "API_KEY=\nAPI_URL=https://example.com"), ("src/a.ts", "// never use secretAccessKey here\nexport const a = 1;"),
                     ("server/s3.ts", "const id = process.env.AWS_ACCESS_KEY_ID"), ("src/b.ts", "if (event.key === 'Enter') token = next;")):
        assert check.file(path, ok) == "", path


def test_unsafe_step_is_rewritten_then_marked(tmp_path: Path):
    seen = []

    def answer(props, text):
        if "steps" in props:
            return {"steps": ["Create the storage service", "Add the gallery page", "Test the app"]}
        seen.append(text)
        bad = "Create the storage service" in text.rsplit("\n", 1)[-1]
        return {"actions": ["Use AWS_SECRET_ACCESS_KEY in the service" if bad else "Add it"], "check": "ok"}

    (tmp_path / "AGENTS.md").write_text(APP, encoding="utf-8")
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    app, out = make_app(tmp_path, Model(answer=answer), answers=["y"])
    app.handle_command("/plan")
    plan = (tmp_path / "PLAN.md").read_text(encoding="utf-8")
    assert "**Unsafe**" in plan and "anyone can read them" in plan and "Unsafe: step 1" in out.getvalue()
    correction = next(t for t in seen if "These parts were wrong" in t)
    assert "Use AWS_SECRET_ACCESS_KEY" not in correction and plan.count("**Unsafe**") == 1 and "**Check first**" not in plan


# -- a folder without a project ------------------------------------------------------------------------------

def test_empty_folder_starts_with_creating_the_project(tmp_path: Path):
    root = tmp_path / "Simple App"
    root.mkdir()
    (root / "AGENTS.md").write_text(APP, encoding="utf-8")
    prompts = []

    def answer(props, text):
        prompts.append(text)
        if "steps" in props:
            return {"steps": ["Inspect existing codebase structure", "Create the Angular project", "Add the login page", "Review requirements", "Test the app", "Build the gallery"]}
        return {"actions": ["Do it"], "check": "ok"}

    app, _ = make_app(root, Model(answer=answer), answers=["y"])
    app.handle_command("/plan")
    plan = (root / "PLAN.md").read_text(encoding="utf-8")
    titles = [line for line in plan.splitlines() if line.startswith("### ")]
    assert titles == ["### [ ] 1. Create the Angular 19 project", "### [ ] 2. Add the login page", "### [ ] 3. Test the app", "### [ ] 4. Build the gallery"]
    assert "npx -y @angular/cli@19 new simple-app --directory . --defaults" in plan and "no app.module.ts" in prompts[0] and len(prompts) == 4


def test_a_new_plan_does_not_see_notes_about_the_old_one(tmp_path: Path):
    prompts = []

    def answer(props, text):
        prompts.append(text)
        return {"steps": ["Add the login page", "Build the gallery", "Test it"]} if "steps" in props else {"actions": ["Do it"], "check": "ok"}

    app, _ = make_app(tmp_path, Model(answer=answer), answers=["y", "y"])
    app.handle_command("/plan a photo gallery")
    count = len(prompts)
    app.handle_command("/plan")
    assert len(prompts) > count and all("The plan is in" not in p for p in prompts)


def test_has_code_and_names(tmp_path: Path):
    (tmp_path / "notes.md").write_text("x", encoding="utf-8")
    assert not has_code(tmp_path)
    (tmp_path / "app.py").write_text("x = 1", encoding="utf-8")
    assert has_code(tmp_path) and " new app-2024-shop " in create_angular(Path("C:/x/2024 Shop")).commands[0]
    assert [s.title for s in start_empty([Step("Review the code"), Step("Create the project")], None)] == ["Create the project"]


def test_files_named_only_in_the_instructions(tmp_path: Path):
    (tmp_path / "here.md").write_text("x", encoding="utf-8")
    c = PlanChecker(tmp_path, [], PackageLookup())
    found = c.check(Step("a", ["Read package.json", "Open src/app/auth.service.ts", "Use Node.js", "Create docs/new.md", "Update src/x.ts and README"])).problems
    assert [p.split("`")[1] for p in found] == ["package.json", "src/app/auth.service.ts", "src/x.ts"]
    c.learn(create_angular(tmp_path))
    assert c.check(Step("b", ["Read package.json and src/app/app.component.ts"])).problems == []


def test_facts_only_for_cognito_in_a_browser_app():
    assert "aws-amplify" in facts("an Angular app with AWS Cognito") and not facts("a Python API with Cognito") and not facts("an Angular blog")
    assert SafetyCheck(APP).step(Step("x", [facts("Angular Cognito")])) == []
