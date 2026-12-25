"""Find demands that exclude each other before a plan is written, such as "no downtime" with a 20-minute lock.

The model only names the broken demand. Its own verdict is not asked for: in tests it said that all demands
fit together right after naming the one that cannot be met.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from picocoder.skills.base import STRING, json_object, one_line, text_list

if TYPE_CHECKING:
    from picocoder.llm import OllamaClient

MIN_WORDS = 6  # "a photo gallery" has nothing that can conflict
NOTE = "Known conflict in this request:"
SCHEMA = json_object(requirements=text_list(1, 5), effect_on_users=STRING, broken_requirement=STRING)
PROMPT = (
    "You check a request before it is planned. requirements: each demand in the request. effect_on_users: what users notice "
    "while the demands are carried out, literally and at the stated times. broken_requirement: the demand that this effect "
    "breaks, or 'none'. Reply in JSON."
)
_NONE = re.compile(r"^\W*(?:$|none\b|nothing\b|n/?a\b|null\b|no(?:\W*$|[.,;:(]|\s+(?:demand|requirement)s?\b))", re.IGNORECASE)


@dataclass(frozen=True)
class Conflict:
    demand: str
    effect: str

    def note(self) -> str:
        """Added to the request, so the answer deals with the conflict."""
        return f"{NOTE} {self.demand} - {self.effect} Say this first, then plan the best way around it."


def find_conflict(client: "OllamaClient", model: str, request: str) -> Conflict | None:
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": one_line(request, 2000)}]
    data = client.chat_json(model, messages, SCHEMA, 300, 0.0) or {}
    demand = one_line(data.get("broken_requirement"), 200)
    if not demand or _NONE.match(demand):
        return None
    return Conflict(demand, one_line(data.get("effect_on_users"), 300))
