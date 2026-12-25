"""Long commands: 10 minutes for installs, a live line while they run, and a turn that stops when one runs out of time."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from picocoder.command_safety import LONG_TIMEOUT, slow_command
from picocoder.context_manager import check_pairing
from picocoder.llm import ChatResult
from picocoder.skills import build
from picocoder.tools import TIMEOUT_MARK, duration, one_command, powershell_form, run_command
from tests.test_display_and_failures import make_app
from tests.test_llm_parsing import _call


@pytest.mark.parametrize("command", [
    "npm install", "npm i -D typescript", "npm ci", "npm install @angular/material@19", "yarn", "yarn add rxjs",
    "pnpm install", "npx -y @angular/cli@19 new frontend --defaults", "npx ng build", "ng new app", "ng add @angular/material",
    "ng build", "npm run build", "pip install requests", "python -m pip install -r requirements.txt", "pip3 install x",
    "git clone https://example.com/r.git", "terraform init", "terraform apply", "dotnet restore",
    "cd C:/_projects/simple-app/frontend && npm install @angular/material@19", "Set-Location x; npm.cmd ci",
])
def test_slow_commands(command):
    assert slow_command(command)


@pytest.mark.parametrize("command", [
    "git status", "npm run lint", "npm test", "dir", "Get-ChildItem", "ng version", "pip list", "terraform fmt",
    "cd frontend && git status", "",
])
def test_quick_commands(command):
    assert not slow_command(command)


def test_build_uses_the_same_long_time():
    assert build.COMMAND_TIMEOUT == LONG_TIMEOUT == 600


def test_messages_name_the_slow_part_and_work_in_powershell():
    command = "cd C:/_projects/simple-app/frontend && npm install @angular/material@19"
    assert one_command(command) == "npm install @angular/material@19"
    assert one_command("cd x && git status") == "git status"
    assert powershell_form(command) == "cd C:/_projects/simple-app/frontend; npm install @angular/material@19"
    assert duration(600) == "10 minutes" and duration(60) == "1 minute" and duration(45) == "45 seconds"


# -- running ---------------------------------------------------------------------------------------------

def _python(code: str) -> str:
    return f'& "{sys.executable}" -c "{code}"'


def test_lines_arrive_while_the_command_runs():
    seen: list[str] = []
    code, out = run_command(
        _python("import sys,time\n"
                "for t in ['one','two\\x1b[32m!\\x1b[0m','three']: sys.stdout.write(t + '\\r'); sys.stdout.flush(); time.sleep(0.4)\n"
                "print('done')"),
        timeout=30, on_line=seen.append,
    )
    assert code == 0 and "done" in out
    assert seen[:3] == ["one", "two!", "three"] and seen[-1] == "done"
    assert "\r" not in out


def test_a_command_that_runs_too_long_is_killed():
    code, out = run_command(_python("import time; time.sleep(20)"), timeout=2)
    assert code == 124 and f"{TIMEOUT_MARK} 2s and was killed]" in out


def test_run_shell_gives_installs_ten_minutes(make_toolbox):
    limits: list[int] = []
    tb = make_toolbox(shell_runner=lambda c, t: limits.append(t) or (0, "ok"))
    tb.execute("run_shell", {"command": "npm install @angular/material@19"})
    tb.execute("run_shell", {"command": "git status"})
    assert limits == [600, 60] and tb.timed_out is None


def test_a_timeout_is_recorded_with_a_note_for_the_model(make_toolbox):
    tb = make_toolbox(shell_runner=lambda c, t: (124, f"added 12 packages\n{TIMEOUT_MARK} {t}s and was killed]"))
    out = tb.execute("run_shell", {"command": "npm ci"})
    assert tb.timed_out == ("npm ci", 600)
    assert "stopped after 10 minutes" in out and "Do not run it again" in out


def test_exit_code_124_alone_is_not_a_timeout(make_toolbox):
    tb = make_toolbox(shell_runner=lambda c, t: (124, "a tool that exits with 124 itself"))
    tb.execute("run_shell", {"command": "npm ci"})
    assert tb.timed_out is None


def test_live_line_is_cleared_and_leaves_nothing(make_toolbox):
    tb = make_toolbox(shell_runner=lambda c, t: (tb._live_line("added 1 package"), (0, "ok"))[1])
    assert tb.execute("run_shell", {"command": "npm ci"}) == "Exit code: 0\nok"
    assert tb._live_line is None and "running ·" not in tb.safety.console.file.getvalue()


# -- the turn --------------------------------------------------------------------------------------------

def test_a_timeout_stops_the_turn_and_says_what_to_run(tmp_path: Path):
    command = "cd C:/_projects/simple-app/frontend && npm install @angular/material@19"
    app, fake, out = make_app(tmp_path, [
        ChatResult(tool_calls=[_call("run_shell", command=command)]),
        ChatResult(content="never asked for"),
    ], auto_safe_shell=True)
    app.tools._shell_runner = lambda c, t: (124, f"npm warn deprecated tar\n{TIMEOUT_MARK} {t}s and was killed]")
    app.run_turn("install material")
    text = out.getvalue()
    assert "`npm install @angular/material@19` ran out of time after 10 minutes and was stopped." in text
    assert "cd C:/_projects/simple-app/frontend; npm install @angular/material@19" in text
    assert "never asked for" not in text and len(fake.calls) == 1 and check_pairing(app.messages)
    app.tools._shell_runner = lambda c, t: (0, "ok")
    app.run_turn("again")
    assert app.tools.timed_out is None
