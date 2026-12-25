"""Built-in skills: jobs that picocoder runs step by step itself, using the model only for small parts.

A small model does not follow a long instruction reliably, so a skill is code: it decides when to
start, which model to use, what the model may do and what shape each reply must have.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from picocoder.skills import build, interview, plan

if TYPE_CHECKING:
    from picocoder.main import App


@dataclass(frozen=True)
class Skill:
    name: str
    command: str
    matches: Callable[[str], bool]
    run: Callable[["App", str], bool]  # returns False when the skill could not run
    applies: Callable[["App"], bool] = lambda app: True  # for plain messages; the slash command always works


SKILLS = (
    Skill("interview", "/interview", interview.matches, interview.run),
    Skill("plan", "/plan", plan.matches, plan.run),
    Skill("build", "/build", build.matches, build.run, build.has_plan),
)


def find_skill(text: str) -> Skill | None:
    """The skill that a plain message asks for, if any."""
    return next((s for s in SKILLS if s.matches(text)), None)


def skill_for_command(command: str) -> Skill | None:
    return next((s for s in SKILLS if s.command == command), None)
