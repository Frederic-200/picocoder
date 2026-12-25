"""Shared offline fixtures: a ToolBox in a temp workspace with scripted confirmation answers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable

import pytest
from rich.console import Console

from picocoder.config import Config
from picocoder.safety import Safety, UndoManager
from picocoder.tools import ToolBox


@pytest.fixture(autouse=True)
def no_real_lookups(monkeypatch):
    """Package lookups never reach npm or PyPI in tests: without a fake client they count as offline."""
    from picocoder.skills import plan_checks

    def refuse(*args, **kwargs):
        raise plan_checks.httpx.ConnectError("tests are offline")

    monkeypatch.setattr(plan_checks.PackageLookup, "_client", staticmethod(refuse))


@pytest.fixture(autouse=True)
def no_real_aws(monkeypatch, tmp_path_factory):
    """run_shell does not check against this laptop's AWS CLI in tests; a test that wants it sets `aws` itself."""
    from picocoder import command_check, tools

    missing = tmp_path_factory.getbasetemp() / "no-aws" / "ac.index"
    monkeypatch.setattr(tools, "AwsCommands", lambda: command_check.AwsCommands(missing))


class ScriptedAsk:
    """Returns queued answers; defaults to 'y'. Records every question asked."""

    def __init__(self, answers: list[str] | None = None, default: str = "y"):
        self.answers = list(answers or [])
        self.default = default
        self.questions: list[str] = []

    def __call__(self, question: str) -> str:
        self.questions.append(question)
        return self.answers.pop(0) if self.answers else self.default


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


@pytest.fixture
def make_toolbox(workspace: Path) -> Callable[..., ToolBox]:
    def factory(answers: list[str] | None = None, default: str = "y", shell_runner=None, **cfg) -> ToolBox:
        config = Config(workspace_root=workspace, **cfg)
        console = Console(file=io.StringIO(), width=120)
        ask = ScriptedAsk(answers, default)
        safety = Safety(config, console, ask)
        tb = ToolBox(config, safety, UndoManager(workspace), shell_runner=shell_runner)
        tb.ask = ask  # type: ignore[attr-defined]  # for assertions
        return tb

    return factory
