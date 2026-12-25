"""Decide what a message asks for: only an answer (then file edits are off for that turn), a plan or a change.

Small models sometimes edit files when asked a plain question. The rule is deterministic and leans
towards allowing edits: every sentence must look like a question, and no clause may ask for a change.
"""

from __future__ import annotations

import re

_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?](?=\w)[^.!?\n]*)*[.!?]*")  # keeps names such as app.py whole
_CLAUSE = re.compile(r",|;|:|\b(?:and|then|but|so)\b", re.IGNORECASE)
_FILLER = re.compile(
    r"^(?:(?:please|pls|kindly|also|just|now|ok|okay|hey|hi|hello|well|"
    r"can you|could you|would you|will you|can we|could we|why don'?t you|why not|how about you|"
    r"i want you to|i need you to|i'd like you to|help me(?: to)?|let'?s|go ahead)\b[\s,]*)+",
    re.IGNORECASE,
)
_CHANGE = re.compile(
    r"^(?:fix|add|change|edit|update|create|make|write|remove|delete|rename|refactor|implement|replace|"
    r"convert|move|insert|append|improve|optimi[sz]e|rewrite|modify|correct|build|generate|apply|clean|"
    r"format|adjust|extend|solve|resolve|revert|port|migrate|simplify|wrap|split|merge|put|turn|set)\b",
    re.IGNORECASE,
)
_QUESTION = re.compile(
    r"^(?:what|what's|whats|which|where|where's|who|who's|whose|when|why|how|how's|"
    r"is|are|was|were|does|did|do you|has|have|should|would|could|can|will|"
    r"explain|describe|summari[sz]e|tell me|show me|list|find|search|count)\b",
    re.IGNORECASE,
)
_GREETING = re.compile(r"^(?:hi|hello|hey|thanks|thank you|ok|okay|please)\W*$", re.IGNORECASE)


_PLAN = re.compile(
    r"^(?:plan\s+(?:an?|the|my|our|this|that|how|for|out|to|\d|[\w-]+ing)\b"
    r"|(?:i\s+(?:need|want|would like)|give me|make|create|write|draft|prepare|propose|suggest|show me|design|outline|come up with)\s+"
    r"(?:(?!(?:with|for|of|in|from|about|to|on|that|and|which)\b)[\w'-]+\s+){0,5}?plan\b"
    r"(?!\.\w|\s+(?:page|file|table|model|component|screen|view|button|field|class|type|id|route|form|column)\b))",
    re.IGNORECASE,
)


_NO_FILES = re.compile(
    r"\b(?:don'?t|dont|do\s+not|never|no\s+need\s+to|without)\s+(?:\w+\s+){0,2}?"
    r"(?:create|creating|make|making|write|writing|save|saving|edit|editing|change|changing|touch|touching|add|adding)\b"
    r"(?:\s+[\w'-]+){0,3}?\s+(?:files?|anything)\b"
    r"|\bno\s+(?:new\s+)?files?\b"
    r"|\bwithout\s+(?:a\s+|any\s+)?files?\b"
    r"|\b(?:just|only)\s+(?:give\s+me\s+)?(?:the\s+)?text\b"
    r"|\b(?:just|only)\s+(?:here\s+)?in\s+(?:the\s+)?chat\b"
    r"|\bhere\s+in\s+(?:the\s+)?chat\b",
    re.IGNORECASE,
)


def forbids_files(text: str) -> bool:
    """True when the message says not to create or change any file (the answer belongs in the chat)."""
    return bool(_NO_FILES.search(text))


def _clauses(text: str) -> list[str]:
    return [_FILLER.sub("", c.strip()) for s in _SENTENCE.findall(text) for c in _CLAUSE.split(s.strip())]


def wants_plan(text: str) -> bool:
    """True when the message asks for a plan to be written, not when it only mentions one."""
    return any(_PLAN.match(c) for c in _clauses(text))


def job_for(text: str) -> str | None:
    """Which of the user's models fits the message: "talk" or "code". None when the wording does not say."""
    if wants_plan(text):
        return "talk"
    if any(_CHANGE.match(c) for c in _clauses(text)):
        return "code"
    return "talk" if is_question_only(text) else None


def is_question_only(text: str) -> bool:
    """True when the message asks something and requests no change."""
    found = False
    for raw in _SENTENCE.findall(text):
        sentence = raw.strip()
        if not sentence or not re.search(r"\w", sentence) or _GREETING.match(sentence):
            continue
        for clause in _CLAUSE.split(sentence):
            if _CHANGE.match(_FILLER.sub("", clause.strip())):
                return False
        if not (sentence.endswith("?") or _QUESTION.match(_FILLER.sub("", sentence)) or _QUESTION.match(sentence)):
            return False
        found = True
    return found
