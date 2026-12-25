"""Commands checked against the AWS CLI's own index before they run, help commands, and why `aws` asks."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from picocoder.command_check import AwsCommands, aws_help, command_problems, real_flags, words
from picocoder.command_safety import help_only, risk
from picocoder.llm import ChatResult
from tests.test_display_and_failures import make_app
from tests.test_llm_parsing import _call

GLOBALS = [("region", "string"), ("profile", "string"), ("output", "string"), ("query", "string"), ("debug", "boolean")]


@pytest.fixture(scope="module")
def aws(tmp_path_factory) -> AwsCommands:
    """A small copy of the AWS CLI's ac.index: the same tables and columns as the real one."""
    path = tmp_path_factory.mktemp("aws") / "ac.index"
    db = sqlite3.connect(path)
    db.execute("create table command_table (command text, full_name text, parent text)")
    db.execute("create table param_table (param_id integer, argname text, type_name text, command text, parent text, "
               "nargs text, positional_arg text, required integer)")
    commands = [("cognito-idp", "aws"), ("s3", "aws"), ("sts", "aws"), ("ecr", "aws"), ("create-user-pool", "aws.cognito-idp"),
                ("list-user-pools", "aws.cognito-idp"), ("cp", "aws.s3"), ("ls", "aws.s3"), ("get-caller-identity", "aws.sts"),
                ("wait", "aws.ecr"), ("image-scan-complete", "aws.ecr.wait")]
    db.executemany("insert into command_table values (?, '', ?)", commands)
    params = [(name, kind, "aws", "", "0", 0) for name, kind in GLOBALS] + [
        ("pool-name", "string", "create-user-pool", "aws.cognito-idp", "0", 1),
        ("policies", "structure", "create-user-pool", "aws.cognito-idp", "0", 0),
        ("deletion-protection", "string", "create-user-pool", "aws.cognito-idp", "0", 0),
        ("cli-input-json", "string", "create-user-pool", "aws.cognito-idp", "0", 0),
        ("max-results", "integer", "list-user-pools", "aws.cognito-idp", "0", 1),
        ("paths", "string", "cp", "aws.s3", "1", 0),
        ("recursive", "boolean", "cp", "aws.s3", "0", 0),
        ("cli-input-json", "string", "get-caller-identity", "aws.sts", "0", 0),
        ("repository-name", "string", "image-scan-complete", "aws.ecr.wait", "0", 1),
    ]
    db.executemany("insert into param_table (argname, type_name, command, parent, positional_arg, required) "
                   "values (?, ?, ?, ?, ?, ?)", params)
    db.commit()
    db.close()
    return AwsCommands(path)


def found(aws, command: str) -> str:
    return "\n".join(command_problems(command, aws))


# -- flags and commands ------------------------------------------------------------------------------

@pytest.mark.parametrize("command, part", [
    ("aws cognito create-user-pool --pool-name x", "Did you mean `aws cognito-idp`?"),
    ("aws cognito-idp create-pool --pool-name x", "`aws cognito-idp create-pool` does not exist"),
    ("aws cognito-idp create-user-pool --pool-id x", "`--pool-id` does not exist for `aws cognito-idp create-user-pool`"),
    ("aws cognito-idp create-user-pool --pool-id x", "needs --pool-name"),
    ("aws cognito-idp create-user-pool --pool-nam=x", "Did you mean `--pool-name`?"),
    ("aws cognito-idp create-user-pool --pool-name x --name y", "`--name` does not exist"),
    ("aws sts get-caller-identity --account", "`--account` does not exist for `aws sts get-caller-identity`"),
    ("aws ecr wait image-scan --repository-name r", "`aws ecr wait image-scan` does not exist"),
    ("aws ecr wait image-scan-complete", "`aws ecr wait image-scan-complete` needs --repository-name"),
    ("npm instal react", "Did you mean `npm install`?"),
    ("git status; git comit -m x", "`git comit` does not exist"),
    ("python -m pip instal x", "`pip instal` does not exist"),
])
def test_what_does_not_exist_is_found(aws, command, part):
    assert part in found(aws, command)


def test_problems_end_with_the_real_flags_required_first(aws):
    problems = command_problems("aws cognito-idp create-user-pool --pool-id x", aws)
    assert problems[-1].startswith("Real flags of `aws cognito-idp create-user-pool`: --pool-name (required), --policies")
    assert "--paths" not in real_flags(aws.flags("aws.s3", "cp"))  # a positional argument is not a flag


@pytest.mark.parametrize("command", [
    "aws cognito-idp create-user-pool --pool-name x",
    "aws cognito-idp create-user-pool --pool-name=x --region us-east-1 --output json",
    "aws --region us-east-1 --debug cognito-idp create-user-pool --pool-name x",
    "aws cognito-idp create-user-pool --cli-input-json file://pool.json",
    "aws s3 cp a.txt s3://b/ --recursive",
    "aws sts get-caller-identity",
    "aws ecr wait image-scan-complete --repository-name r",
    "aws --version", "aws help", "aws cognito-idp help", "aws cognito-idp create-user-pool help",
    "npm install react", "npm --version", "git -C x status", "Get-ChildItem", "$x = 1", "",
])
def test_real_commands_pass(aws, command):
    assert command_problems(command, aws) == []


def test_without_the_aws_cli_nothing_is_checked(tmp_path):
    assert command_problems("aws cognito create --nope", AwsCommands(tmp_path / "none")) == []


def test_old_index_without_flags_checks_only_commands(tmp_path):
    path = tmp_path / "ac.index"
    db = sqlite3.connect(path)
    db.execute("create table command_table (command text, parent text)")
    db.executemany("insert into command_table values (?, ?)", [("s3", "aws"), ("ls", "aws.s3")])
    db.commit()
    db.close()
    old = AwsCommands(path)
    assert command_problems("aws s3 ls --anything", old) == []
    assert "`aws s3 lst` does not exist" in found(old, "aws s3 lst")


# -- help from the index ---------------------------------------------------------------------------

def test_aws_help_comes_from_the_index(aws):
    flags = aws_help(aws, words("aws cognito-idp create-user-pool help"))
    assert "from the AWS CLI's own list" in flags and "--pool-name (required)" in flags
    assert "create-user-pool, list-user-pools" in aws_help(aws, words("aws cognito-idp help"))
    assert "cognito-idp" in aws_help(aws, words("aws help"))
    assert "image-scan-complete" in aws_help(aws, words("aws ecr wait help"))
    assert "Did you mean `aws cognito-idp`?" in aws_help(aws, words("aws cognito help"))


def test_long_aws_help_is_cut(tmp_path):
    path = tmp_path / "ac.index"
    db = sqlite3.connect(path)
    db.execute("create table command_table (command text, parent text)")
    db.executemany("insert into command_table values (?, 'aws')", [(f"service-number-{i:03}",) for i in range(400)])
    db.commit()
    db.close()
    text = aws_help(AwsCommands(path), ["aws", "help"])
    assert len(text) < 1700 and "(400 in all)" in text


# -- help-only commands and the safe list -----------------------------------------------------------------

@pytest.mark.parametrize("command", [
    "aws help", "aws cognito-idp help", "aws cognito-idp create-user-pool help", "aws.exe s3 cp help",
    "npm --help", "npm install --help", "npm.cmd install -h", "pip install --help", "python -m pip install --help",
    "pip help install", "git commit -h", "git -h",
])
def test_help_only_runs_alone(tmp_path, command):
    assert help_only(command, tmp_path) and risk(command, tmp_path) == ""


@pytest.mark.parametrize("command, why", [
    ("npx -y cowsay --help", "npx downloads"),
    ("python x.py --help", "runs a Python program"),
    ("git commit --help", "opens the git manual in your browser"),
    ("git help commit", "opens the git manual in your browser"),
    ("npm help install", "not on the safe list"),
    ("aws s3 cp a s3://b --help; aws s3 rm s3://b/a", "changes cloud resources"),
    ("aws cognito-idp delete-user-pool --user-pool-id x help", "changes cloud resources"),
    ("npx ng build --help", ""),  # `ng build` was safe already; only `ng help` needs a local Angular CLI
])
def test_other_help_forms_follow_the_safe_list(tmp_path, command, why):
    assert not help_only(command, tmp_path)
    assert why in risk(command, tmp_path) if why else risk(command, tmp_path) == ""


def test_ng_help_needs_the_projects_own_angular_cli(tmp_path):
    assert not help_only("npx ng generate --help", tmp_path)
    (tmp_path / "node_modules" / ".bin").mkdir(parents=True)
    (tmp_path / "node_modules" / ".bin" / "ng.cmd").write_text("", encoding="utf-8")
    assert help_only("npx ng generate --help", tmp_path) and help_only("ng generate component --help", tmp_path)
    assert not help_only("npx -y ng generate --help", tmp_path)


@pytest.mark.parametrize("command, why", [
    ("aws --version", ""),
    ("aws sts get-caller-identity", "it reads your AWS account"),
    ("aws s3 ls", "it reads your AWS account"),
    ("aws --region eu-west-1 cognito-idp list-user-pools --max-results 5", "it reads your AWS account"),
    ("aws ecr wait image-scan-complete --repository-name r", "it reads your AWS account"),
    ("aws cognito-idp create-user-pool --pool-name x", "changes cloud resources"),
    ("aws s3 rm s3://b/a", "changes cloud resources"),
    ("aws configure set region eu-west-1", "it changes your AWS settings"),
])
def test_aws_reasons_tell_reading_from_changing(tmp_path, command, why):
    assert risk(command, tmp_path) == why


# -- run_shell ------------------------------------------------------------------------------------------

def test_wrong_command_is_sent_back_without_asking(make_toolbox, aws):
    ran = []
    tb = make_toolbox(shell_runner=lambda c, t: ran.append(c) or (0, "made"))
    tb.aws = aws
    out = tb.execute("run_shell", {"command": "aws cognito-idp create-user-pool --pool-id x"})
    assert out.startswith("ERROR: not run") and "--pool-name (required)" in out and "call run_shell again" in out
    assert ran == [] and tb.ask.questions == [] and tb.bad_commands == 1
    assert "Sent back to the model" in tb.safety.console.file.getvalue()


def test_right_command_asks_as_before(make_toolbox, aws):
    tb = make_toolbox(shell_runner=lambda c, t: (0, "made"))
    tb.aws = aws
    out = tb.execute("run_shell", {"command": "aws cognito-idp create-user-pool --pool-name x"})
    assert out == "Exit code: 0\nmade" and len(tb.ask.questions) == 1 and tb.bad_commands == 0


def test_auto_all_checks_too(make_toolbox, aws):
    tb = make_toolbox(shell_runner=lambda c, t: (0, "made"), auto_approve_shell=True)
    tb.aws = aws
    assert tb.execute("run_shell", {"command": "aws cognito create-user-pool"}).startswith("ERROR: not run")


def test_aws_help_is_answered_from_the_index_and_runs_alone_in_auto_on(make_toolbox, aws):
    ran = []
    tb = make_toolbox(shell_runner=lambda c, t: ran.append(c) or (0, "x" * 150_000), auto_safe_shell=True)
    tb.aws = aws
    out = tb.execute("run_shell", {"command": "aws cognito-idp create-user-pool help"})
    assert "--pool-name (required)" in out and ran == [] and tb.ask.questions == []


def test_help_asks_in_auto_off(make_toolbox):
    tb = make_toolbox(answers=["n"], shell_runner=lambda c, t: (0, "usage"))
    assert "rejected" in tb.execute("run_shell", {"command": "npm install --help"})


def test_long_help_keeps_its_start(make_toolbox):
    page = "Usage: tool [options]\n" + "  --flag  text\n" * 2000 + "THE END"
    tb = make_toolbox(shell_runner=lambda c, t: (0, page), auto_safe_shell=True)
    out = tb.execute("run_shell", {"command": "pip install --help"})
    assert out.startswith("Exit code: 0\nUsage: tool") and "help cut here" in out and "THE END" not in out
    assert len(out) < 3200 and tb.ask.questions == []


def test_second_wrong_command_stops_the_turn(tmp_path: Path, aws):
    bad = "aws cognito-idp create-user-pool --pool-id x"
    app, fake, out = make_app(tmp_path, [
        ChatResult(tool_calls=[_call("run_shell", command=bad)]),
        ChatResult(tool_calls=[_call("run_shell", command=bad + " --name y")]),
        ChatResult(content="never asked for"),
    ])
    app.tools.aws = aws
    app.run_turn("make a user pool")
    text = out.getvalue()
    assert "two commands that do not exist" in text and "never asked for" not in text
    assert len(fake.calls) == 2
    app.run_turn("again")  # a new turn starts counting again
    assert app.tools.bad_commands <= 1


# -- /plan -------------------------------------------------------------------------------------------------

def test_plan_steps_get_flag_problems(tmp_path, aws):
    from picocoder.skills.plan import Step
    from picocoder.skills.plan_checks import PlanChecker
    from tests.test_plan_checks import Registry

    checker = PlanChecker(tmp_path, [], Registry(), aws)
    report = checker.check(Step("x", commands=["aws cognito-idp create-user-pool --pool-id x"]))
    assert any("`--pool-id` does not exist" in p for p in report.problems)
    assert any("Real flags of" in p for p in report.problems)
    assert checker.check(Step("x", commands=["aws cognito-idp create-user-pool --pool-name x"])).problems == []
