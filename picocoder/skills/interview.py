"""Interview skill: one multiple-choice question at a time, then AGENTS.md written from the answers.

The model only proposes topics, questions and a digest, each forced into a JSON schema. picocoder
keeps the answers and writes the file, so decisions cannot be lost or invented by the model.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.text import Text

from picocoder.config import RULES_FILES, find_file, load_rules
from picocoder.display import section
from picocoder.llm import OllamaError
from picocoder.skills import open_questions as oq
from picocoder.skills.base import STRING as _STRING, SkillRun, find_how_to, one_line
from picocoder.skills.open_questions import END_MARK, START_MARK
from picocoder.tools import read_text

if TYPE_CHECKING:
    from picocoder.main import App

FALLBACK_TOPICS = [
    "main goal and who will use it", "must-have features of the first version", "where data is stored",
    "login and access", "look and layout", "testing", "deployment",
]
MIN_TOPICS, MAX_TOPICS = 5, 8
MAX_FOLLOW_UPS = 4  # extra questions raised by the user's own answers
IDEA_MAX_CHARS = 1500
MAX_EMPTY_ANSWERS = 3
SKIP_WORDS = {"/skip", "skip", "next", "pass"}

# -- trigger ---------------------------------------------------------------------------------

_ASK = r"(?:interview(?:ing)?|grill(?:ing)?|grind(?:ing)?|quiz(?:zing)?|question(?:ing)?)\s+me\b|ask(?:ing)?\s+me\s+(?:some\s+|a few\s+)?questions\b"
_TRIGGER = re.compile(_ASK, re.IGNORECASE)
_NOT_WANTED = re.compile(
    r"\b(?:don'?t|do not|never|without|stop|no need to|instead of|why|did|didn'?t|when)(?:\s+\w+){0,2}\s+(?:" + _ASK + ")",
    re.IGNORECASE,
)
_NAMED_THING = re.compile(
    r"(?:" + _ASK + r")[\"'`]?\s+(?:button|page|form|link|text|label|screen|feature|section|menu|function|command)\b",
    re.IGNORECASE,
)


def matches(text: str) -> bool:
    """True when the user asks to be interviewed, not when the words only name something."""
    return bool(_TRIGGER.search(text)) and not _NOT_WANTED.search(text) and not _NAMED_THING.search(text)


_ASKS_OPEN = re.compile(r"\b(?:open|unanswered|remaining)\s+questions?\b", re.IGNORECASE)
_ONE_BY_ONE = re.compile(r"\b(?:one|1)\s+(?:by|at)\s+(?:one|1|a\s+time)\b", re.IGNORECASE)
# Words that ask for an interview or point at the notes, but say nothing about what to build.
_FILLER = set(
    "a about again all an and any are as ask asking at based be before by can could do each every few file files "
    "first for from go grill grind have i in interview interviewing is it let lets list me md more my need note notes "
    "now of on one our ours please project question questioning questions quiz remaining s so some start that the them "
    "then these this those through time to unanswered up us using via want we what which will with you your".split()
)


def has_description(text: str) -> bool:
    """True when the words say what to build, not only "interview me"."""
    rest = _ONE_BY_ONE.sub(" ", _TRIGGER.sub(" ", text or ""))
    rest = re.sub(r"[\w./\\-]+\.md\b", " ", rest)
    return len([w for w in re.findall(r"[a-z0-9]+", rest.lower()) if w not in _FILLER]) >= 2


def near_copy(a: str, b: str) -> bool:
    """True when one option only repeats the other ("Yes" next to "yes, for production")."""
    x, y = (set(re.findall(r"[a-z0-9]+", s.lower())) for s in (a, b))
    return not x or not y or x <= y or y <= x


def wants_notes(text: str) -> bool:
    """Ask the notes' own open questions: when the words name them, or say nothing about what to build."""
    return bool(_ASKS_OPEN.search(text or "")) or not has_description(text)


# -- what the model is asked for ---------------------------------------------------------------

TOPICS_SCHEMA = {
    "type": "object",
    "properties": {
        "project": _STRING,
        "topics": {"type": "array", "minItems": MIN_TOPICS, "maxItems": MAX_TOPICS, "items": _STRING},
    },
    "required": ["project", "topics"],
}
# (key, label, field): the option labels of "How to work with me", section 3. The model only fills in the field and
# never sees the labels, because it copied them into its answers.
OPTION_KINDS = (
    ("recommended", "Recommended if you want", "user_wants"),
    ("good", "Good choice if you want", "user_wants"),
    ("best", "Best if you prefer", "user_prefers"),
)
QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"question": _STRING} | {
        key: {
            "type": "object",
            "properties": {"choice": _STRING, reason: _STRING, "tradeoff": _STRING},
            "required": ["choice", reason, "tradeoff"],
        }
        for key, _, reason in OPTION_KINDS
    },
    "required": ["question"] + [key for key, _, _ in OPTION_KINDS],
}
FOLLOW_UP_SCHEMA = {"type": "object", "properties": {"next_decision": _STRING}, "required": ["next_decision"]}
DIGEST_SCHEMA = {
    "type": "object",
    "properties": {"rules": {"type": "array", "minItems": 8, "maxItems": 8, "items": _STRING}},
    "required": ["rules"],
}
TOPICS_PROMPT = (
    "You prepare an interview about a software project before any code is written. "
    "project: one sentence saying what will be built, using only what the user said. "
    "topics: the open technical and scope decisions to settle with the user, most important first. "
    "Each topic names a decision, not a feature, and starts with who, where, which, how or what. "
    "Examples for a notes app: where notes are stored, which service checks the login, who can read a note, "
    "what size limits apply, which UI library is used, where the app is hosted, what is left out of version one. "
    "Ignore anything the user says about files for agents or being interviewed. Reply in JSON."
)
QUESTION_PROMPT = (
    "You interview the user about a software project before any code is written. "
    "Write one multiple-choice question that settles the given topic. Answer the topic directly: a topic about limits "
    "gets different limits, a topic about a service gets different services, a topic about people gets different groups. "
    "The three options are alternatives: choosing one rules out the others. They fit what is already decided.\n"
    "recommended: the best fit for a small first version. good: a solid alternative. best: for a special preference.\n"
    "user_wants and user_prefers: the benefit that only this choice gives in this project, as a noun phrase of 3 to 8 words. "
    "tradeoff: the main downside of that choice. Keep each under 12 words. Use simple words. Reply in JSON."
)
NOT_SETTLED = "none"
SETTLED_PROMPT = (
    "Match a topic to what the user said. words: the one listed statement that answers the topic, copied exactly, or "
    "'none' when no statement answers it. Most topics are 'none'. Example statements: Postgres / hosted on Render. "
    "Topic 'where the app is hosted' gives 'hosted on Render'. Topic 'which database is used' gives 'Postgres'. "
    "Topic 'which UI library is used' gives 'none'. Reply in JSON."
)
FOLLOW_UP_PROMPT = (
    "The user gave an answer about their software project. Name the one decision the developer must ask about next to "
    "build exactly what the answer says. Examples: answer 'users can leave comments' gives 'who can delete a comment'; "
    "answer 'use Stripe' gives 'which payment methods Stripe accepts'; answer 'send a weekly email' gives "
    "'what the weekly email contains'. next_decision: a short phrase about the answer itself, starting with who, where, "
    "which, how or what. Reply in JSON."
)
DIGEST_PROMPT = (
    "Summarize these working rules for coding agents as 8 short instructions, each under 18 words. "
    "Cover when to act at once, when to plan first, how to ask questions and when to wait for approval. "
    "Use only what the text says. Reply in JSON."
)
NOTES_OPTIONS_PROMPT = (
    "The user's project notes hold an open question. Write answer options for it. Answer the question directly: "
    "a question about a service gets different services, a question about numbers gets different numbers. "
    "The options are alternatives: choosing one rules out the others. When an assumed answer is given, the options "
    "must differ from it.\n"
    "recommended: the best fit for a small first version. good: a solid alternative. best: for a special preference.\n"
    "user_wants and user_prefers: the benefit that only this choice gives in this project, as a noun phrase of 3 to 8 words. "
    "tradeoff: the main downside of that choice. Keep each under 12 words. Use simple words. Reply in JSON."
)
ASSUMED_LABEL = "(already assumed in your notes)"


@dataclass
class Question:
    text: str
    options: list[tuple[str, str]] = field(default_factory=list)  # (choice, label with its trade-off)


@dataclass
class Notes:
    project: str
    decisions: list[tuple[str, str]] = field(default_factory=list)
    open_questions: list[tuple[str, str]] = field(default_factory=list)  # (topic, assumed default)

    def __bool__(self) -> bool:
        return bool(self.decisions or self.open_questions)

    def lines(self) -> list[str]:
        out = [f"- {topic}: {answer}" for topic, answer in self.decisions]
        out += [f"- OPEN: {topic}" + (f" (assume: {default})" if default else "") for topic, default in self.open_questions]
        return out


class _Finish(Exception):
    """The user typed /done."""


class _Stop(Exception):
    """The user typed /stop."""


_OFF_TOPIC = re.compile(r"\bagents?\b|\bonboarding\b|\binterview|\.md\b|how to work", re.IGNORECASE)


def clean_topics(data: dict[str, Any] | None, minimum: int = 3) -> list[str]:
    """Usable, distinct topics from the model, or the fixed list when there are fewer than `minimum`."""
    raw = (data or {}).get("topics")
    topics: list[str] = []
    for item in raw if isinstance(raw, list) else []:
        topic = one_line(item, 70).strip(" .:-")
        if topic and not _OFF_TOPIC.search(topic) and topic.lower() not in {t.lower() for t in topics}:
            topics.append(topic)
    return topics[:MAX_TOPICS] if len(topics) >= minimum else list(FALLBACK_TOPICS)


# Openers that would double the label ("want" + "want ...").
_LABEL_ECHO = re.compile(
    r"^(?:[\s'\"]*(?:recommended|good choice|best|if|you|they|users?|the user|wants?|needs?|prefers?)\b(?!-))+[\s'\"]*", re.IGNORECASE
)


def clean_question(data: dict[str, Any] | None, asked: set[str]) -> Question | None:
    """A question with at least two different options that was not asked before, else None."""
    data = data or {}
    text = one_line(data.get("question"), 300)
    options: list[tuple[str, str]] = []
    for key, label, field_name in OPTION_KINDS:
        item = data.get(key)
        if not isinstance(item, dict):
            continue
        choice = one_line(item.get("choice"), 140).strip(" .")
        reason = _LABEL_ECHO.sub("", one_line(item.get(field_name), 140)).strip(" .'\"")
        first = reason.split(" ")[0]
        if first[:1].isupper() and first[1:].islower() and first.lower() not in choice.lower():
            reason = reason[0].lower() + reason[1:]  # it continues the label's sentence
        tradeoff = one_line(item.get("tradeoff"), 140).strip(" .")
        if choice and choice.lower() not in {c.lower() for c, _ in options}:
            note = f"({label} {reason})" if reason else f"({label.split(' if ')[0]})"
            options.append((choice, note + (f" Trade-off: {tradeoff}." if tradeoff else "")))
    if not text or len(options) < 2 or text.lower() in asked:
        return None
    return Question(text, options)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {
        "who", "where", "which", "how", "what", "the", "a", "an", "is", "are", "be", "will", "can", "do", "does",
        "to", "of", "for", "in", "and", "use", "used", "user", "users",
    }


def same_topic(a: str, b: str) -> bool:
    """True when two topics share most of their meaningful words."""
    x, y = _words(a), _words(b)
    return not x or not y or len(x & y) / len(x | y) >= 0.6


def adds_nothing(topic: str, answer: str) -> bool:
    """True when a follow-up only asks back what the answer says, or copies an example from the prompt."""
    said, asks = ({w.rstrip("s") for w in _words(text)} for text in (answer, topic))
    return asks <= said or (f"'{topic.lower()}'" in FOLLOW_UP_PROMPT.lower() and not asks & said)


def statements(notes: "Notes") -> list[str]:
    """The answers so far, split into single statements (commas inside brackets do not split)."""
    out: list[str] = []
    for _, answer in notes.decisions:
        for part in re.split(r"[,;](?![^()]*\))\s*(?:and\s+)?", answer):
            part = part.strip(" .")
            if len(part) >= 3 and part not in out:
                out.append(part)
    return out


def may_need_follow_up(question: Question, reply: str) -> bool:
    """Only the user's own words can raise something new: not a picked option, not a bare number or size."""
    reply = one_line(reply, 400)
    m = _NUMBERED.match(reply)
    if question.options and (reply.isdigit() or (m and 1 <= int(m.group(1)) <= len(question.options))):
        return bool(m) and len(m.group(2).split()) >= 5
    return bool(re.search(r"[A-Za-z]{3,}", re.sub(r"\d+\s*[A-Za-z]+", "", reply)))


_NUMBERED = re.compile(r"^(\d+)\s*(?:[.,):;-]+\s*|\s(?=(?:but|and|with)\b))(.+)$", re.IGNORECASE)
_UNSURE = re.compile(
    r"^(?:(?:i'?m|i am)\s+)?(?:not sure|unsure|no idea|idk|i don'?t know|(?:you|u)\s+(?:can\s+)?(?:pick|choose|decide)|up to you|any(?:thing)?(?: is fine)?)"
    r"(?:[\s,.]+(?:(?:so\s+)?you\s+(?:can\s+)?(?:pick|choose|decide)|up to you))?\W*$",
    re.IGNORECASE,
)


def read_answer(question: Question, reply: str) -> tuple[str, str]:
    """Turn a reply into ("decided", answer), ("open", assumed default) or ("again", what to say)."""
    reply = one_line(reply, 400)
    default = question.options[0][0] if question.options else ""
    if reply.lower().rstrip(".!") in SKIP_WORDS or _UNSURE.match(reply):
        return "open", default
    if reply.startswith("/"):
        return "again", "During the interview you can use /skip, /done or /stop."
    if question.options and reply.isdigit():
        n = int(reply)
        if 1 <= n <= len(question.options):
            return "decided", question.options[n - 1][0]
        return "again", f"Type a number from 1 to {len(question.options)}, or your own answer."
    m = _NUMBERED.match(reply)
    if m and 1 <= int(m.group(1)) <= len(question.options):
        return "decided", f"{question.options[int(m.group(1)) - 1][0]} ({m.group(2)})"
    return "decided", reply


# -- AGENTS.md -----------------------------------------------------------------------------------

def build_section(notes: Notes, how_to: str, digest: list[str], today: str) -> str:
    out = [START_MARK, "## Start here", f"Project: {notes.project}"]
    if how_to:
        out.append(f"Follow `{how_to}` (read it at the start of every task).")
    if notes.decisions:
        out += ["", f"## Decisions ({today})"] + [f"- {t}: {a}" for t, a in notes.decisions]
    if notes.open_questions:
        out += ["", "## Open questions (ask before building these)"]
        out += [f"- {t}" + (f" (assumed default: {d})" if d else "") for t, d in notes.open_questions]
    if digest:
        out += ["", f"## Working rules (digest of `{how_to}`)"] + [f"- {r}" for r in digest]
    return "\n".join(out + [END_MARK]) + "\n"


def merge_section(existing: str | None, new_section: str) -> str:
    """Replace picocoder's own section, or add it, and keep everything else in the file."""
    if existing is None or not existing.strip():
        return "# Guide for agents\n\n" + new_section
    existing = existing.replace("\r\n", "\n")
    start, end = existing.find(START_MARK), existing.find(END_MARK)
    if 0 <= start < end:
        return existing[:start] + new_section + existing[end + len(END_MARK):].removeprefix("\n")
    return existing.rstrip("\n") + "\n\n" + new_section


# -- the interview ---------------------------------------------------------------------------------

class Interview(SkillRun):
    def __init__(self, app: "App", idea: str):
        super().__init__(app)
        self.idea = idea.strip()[:IDEA_MAX_CHARS]

    def next_question(self, notes: Notes, topic: str, asked: set[str], label: str) -> Question:
        decided = "; ".join(f"{t}: {one_line(a, 120)}" for t, a in notes.decisions) or "nothing yet"
        prompt = f"Project: {notes.project}\nDecided so far: {decided}\nTopic for this question: {topic}"
        for _ in range(2):
            question = clean_question(self.ask_model(label, QUESTION_PROMPT, prompt, QUESTION_SCHEMA, 600), asked)
            if question is not None:
                asked.add(question.text.lower())
                return question
        return Question(f"What should we decide about: {topic}?")

    def already_settled(self, topic: str, notes: Notes) -> str:
        said = statements(notes)
        if not said:
            return ""
        schema = {
            "type": "object",
            "properties": {"words": {"type": "string", "enum": [*said, NOT_SETTLED]}},
            "required": ["words"],
        }
        prompt = "Statements:\n" + "\n".join(said) + f"\n\nTopic: {topic}"
        words = (self.ask_model("checking your earlier answers", SETTLED_PROMPT, prompt, schema, 80) or {}).get("words")
        return words if words in said else ""

    def follow_up(self, own_words: str, notes: Notes, known: list[str]) -> str:
        """One new decision raised by the user's own words that no earlier answer settles. It is asked next."""
        earlier = Notes(notes.project, notes.decisions[:-1])
        decided = "; ".join(f"{t}: {one_line(a, 120)}" for t, a in earlier.decisions) or "nothing yet"
        data = self.ask_model(
            "checking if that needs one more decision", FOLLOW_UP_PROMPT,
            f"Project: {notes.project}\nAlready decided (this replaces what the project text says): {decided}\nUser's answer: {own_words}",
            FOLLOW_UP_SCHEMA, 60,
        )
        topic = next(iter(clean_topics(data and {"topics": [data.get("next_decision")]}, minimum=0)), "")
        if not topic or any(same_topic(topic, other) for other in known) or adds_nothing(topic, own_words):
            return ""
        # The answer that raised it is left out: it names the subject, so it would always look like a match.
        said = self.already_settled(topic, earlier)
        if said:
            self.console.print(Text(f'Skipped "{topic}": you already said "{said}".', style="dim"))
            return ""
        self.console.print(Text(f"Added a question: {topic}", style="cyan"))
        return topic

    def read_reply(self, question: Question) -> tuple[str, str, str]:
        """Show the question and read a usable reply: (kind, value, the reply as typed)."""
        self.console.print(Text(question.text, style="bold"))
        for i, (choice, note) in enumerate(question.options, 1):
            line = Text(f"  {i}. {choice}")
            line.append(f"  {note}", style="dim")
            self.console.print(line)
        empty = 0
        while True:
            reply = (self.app.safety.ask("Your answer> ") or "").strip()
            if not reply:
                empty += 1
                if empty >= MAX_EMPTY_ANSWERS:  # also covers a console that closed
                    raise _Stop
                self.console.print("[dim]Type a number or your own answer. /skip, /done and /stop also work.[/dim]")
                continue
            if reply.lower() == "/done":
                raise _Finish
            if reply.lower() == "/stop":
                raise _Stop
            kind, value = read_answer(question, reply)
            if kind == "again":
                self.console.print(Text(value, style="dim"))
                continue
            return kind, value, reply

    def answer(self, question: Question, topic: str, notes: Notes) -> str:
        """Record the user's answer. Returns their own words when these may raise a new decision."""
        kind, value, reply = self.read_reply(question)
        if kind == "decided":
            notes.decisions.append((topic, value))
            self.console.print(Text(f"Recorded: {value}", style="green"))
        else:
            notes.open_questions.append((topic, value))
            self.console.print(Text("Left open" + (f", assuming: {value}" if value else ""), style="yellow"))
        return reply if kind == "decided" and may_need_follow_up(question, reply) else ""

    # -- the notes' own open questions ----------------------------------------------------------------

    def from_notes(self) -> bool:
        """Ask the open questions written in the project's notes. False: go on with a new-project interview."""
        if not wants_notes(self.idea):
            return False
        c = self.console
        root = self.app.config.workspace_root
        files, questions = oq.read_notes(root, self.idea)
        if not questions:
            if self.idea:
                where = ", ".join(f.name for f in files) or "AGENTS.md or contexts/"
                c.print(Text(f"No open questions found in {where}.", style="yellow"))
            self.idea = ""  # never invent a project from words that do not describe one
            return False
        if not self.idea:
            names = ", ".join(dict.fromkeys(q.name for q in questions))
            ask = f"Ask the {len(questions)} open question{'s' if len(questions) != 1 else ''} from {names}? [Y/n]: "
            if not self.app.safety.confirm_yes_no(ask, default=True):
                return False
        self.notes_interview(files, questions)
        return True

    def project_line(self, files: list[oq.NotesFile]) -> str:
        for file in files:
            m = re.search(r"^Project:\s*(.+)$", file.text, re.MULTILINE)
            if m:
                return one_line(m.group(1), 240)
        for file in files:
            m = re.search(r"^#\s+(.+)$", file.text, re.MULTILINE)
            if m and file.name.lower() == "agents.md":
                title = re.sub(r"^[\w.-]+\.md\s*[-\u2013\u2014:]+\s*", "", m.group(1), flags=re.IGNORECASE)
                return one_line(title or m.group(1), 240)
        return self.app.config.workspace_root.name

    def notes_question(self, q: oq.OpenQuestion, project: str, about: str, label: str) -> Question:
        """The question as the notes word it; option 1 is the default the notes assume, the model adds the rest."""
        kinds = OPTION_KINDS[1:] if q.default else OPTION_KINDS
        schema = {"type": "object", "properties": {k: QUESTION_SCHEMA["properties"][k] for k, _, _ in kinds},
                  "required": [k for k, _, _ in kinds]}
        prompt = f"Project: {project}\nNotes ({q.name}): {about or 'none'}\nOpen question: {q.text}"
        if q.default:
            prompt += f"\nAssumed answer: {q.default}"
        options: list[tuple[str, str]] = [(q.default, ASSUMED_LABEL)] if q.default else []
        for _ in range(2):
            data = self.ask_model(label, NOTES_OPTIONS_PROMPT, prompt, schema, 500)
            made = clean_question({"question": q.text, **data} if isinstance(data, dict) else None, set())
            extra = [o for o in (made.options if made else []) if not any(near_copy(o[0], c) for c, _ in options)]
            if extra:
                return Question(q.text, options + extra)
        return Question(q.text, options)

    def notes_interview(self, files: list[oq.NotesFile], questions: list[oq.OpenQuestion]) -> None:
        c = self.console
        shown, left = questions[: oq.MAX_QUESTIONS], len(questions) - oq.MAX_QUESTIONS
        project = self.project_line(files)
        about = {f.name: oq.summary(f.text) for f in files}
        answers: list[tuple[oq.OpenQuestion, str]] = []
        write = True
        try:
            self.choose_model()
            section(c, "Interview", self.model)
            c.print(
                "[dim]The open questions in your notes, one at a time. Type a number or your own answer. /skip (or skip) leaves a "
                "question open, /done writes your answers now, /stop leaves without changing files. No files change until the end.[/dim]"
            )
            c.print("[yellow]A small model writes the other options and can be wrong. Check any tool or service you do not know.[/yellow]")
            c.print(Text(f"Project: {project}"))
            names = ", ".join(dict.fromkeys(q.name for q in shown))
            c.print(Text(f"{len(shown)} open question{'s' if len(shown) != 1 else ''} from {names}"
                         + (f" ({left} more left for next time)" if left > 0 else "")))
            for n, q in enumerate(shown, 1):
                question = self.notes_question(q, project, about.get(q.name, ""), f"writing options {n} of {len(shown)}")
                section(c, f"Question {n} of {len(shown)}", q.name)
                kind, value, _ = self.read_reply(question)
                if kind == "decided":
                    answers.append((q, value))
                    c.print(Text(f"Recorded: {value}", style="green"))
                else:
                    c.print(Text(f"Left open in {q.name}.", style="yellow"))
        except _Finish:
            pass
        except (_Stop, KeyboardInterrupt):
            write = False
            c.print("\n[yellow]Interview stopped. No file was changed.[/yellow]")
        except OllamaError as exc:
            self.ollama_ok = False
            c.print(Text(str(exc), style="bold red"))
        try:
            self.finish_notes(files, answers, write, project)
        except KeyboardInterrupt:
            c.print("\n[yellow]Cancelled. No more files were changed.[/yellow]")
        finally:
            self.release_model()

    def finish_notes(self, files: list[oq.NotesFile], answers: list[tuple[oq.OpenQuestion, str]], write: bool, project: str) -> None:
        c = self.console
        if not answers:
            c.print("[dim]Nothing was answered, so no file changes.[/dim]")
            return
        section(c, "Your answers")
        lines = [f"- {q.text}: {a}" for q, a in answers]
        for (q, _), line in zip(answers, lines):
            c.print(Text(f"{line}  ({q.name})"))
        written: list[str] = []
        if write:
            root = self.app.config.workspace_root
            today = datetime.date.today().isoformat()
            agents_path = (find_file(root, "AGENTS.md") or root / "AGENTS.md").resolve()
            targets = [f for f in files if any(p.path == f.path for q, _ in answers for p in q.places()) and f.path != agents_path]
            agents = next((f for f in files if f.path == agents_path), None)
            if agents is None:
                try:
                    agents = oq.NotesFile(agents_path, agents_path.name, read_text(agents_path)[0] if agents_path.exists() else "")
                except OSError as exc:
                    c.print(Text(f"{agents_path.name} could not be read, so it was left alone: {exc}", style="red"))
            for file in targets + ([agents] if agents else []):
                try:
                    now = read_text(file.path)[0] if file.path.exists() else ""
                except OSError:
                    now = None
                if now != file.text:
                    c.print(Text(f"{file.name} changed during the interview, so it was left alone.", style="yellow"))
                    continue
                new = oq.apply_answers(file, answers, today, agents=file is agents)
                output = self.app.write_file(file.name, new)
                c.print(Text(output, style="red" if output.startswith("ERROR") else "dim"))
                if output.startswith(("OK", "No change")):
                    written.append(file.name)
        if written:
            config = self.app.config
            config.rules_text, config.rules_source = load_rules(config.workspace_root)
        where = f"They are in {', '.join(written)}." if written else "They are only in this chat."
        self.app.messages += [
            {"role": "user", "content": f"Project: {project}\nI answered open questions from the notes:\n" + "\n".join(lines)
             + f"\n{where} Do not start coding until I ask."},
            {"role": "assistant", "content": "Understood. I will follow these answers and wait for your first task."},
        ]
        c.print(Text(f"{where} No project code has been written.", style="green"))

    def run(self) -> None:
        c = self.console
        if self.from_notes():
            return
        notes = Notes(self.idea)
        write = True
        try:
            if not self.idea:
                self.idea = one_line(self.app.safety.ask("What do you want to build?> "), IDEA_MAX_CHARS)
                if not self.idea:
                    c.print("[dim]No project described. Use /interview <what you want to build>.[/dim]")
                    return
                notes.project = self.idea
            self.choose_model()
            section(c, "Interview", self.model)
            c.print(
                "[dim]One question at a time; your answers can add or remove questions. Type a number or your own answer. /skip leaves a question open, "
                "/done writes the file now, /stop leaves without a file. No files change until the end.[/dim]"
            )
            c.print("[yellow]A small model writes the options and can be wrong. Check any tool or service you do not know.[/yellow]")
            data = self.ask_model("finding the open decisions", TOPICS_PROMPT, self.idea, TOPICS_SCHEMA, 400)
            topics = clean_topics(data)
            notes.project = one_line((data or {}).get("project"), 240) or one_line(self.idea, 240)
            c.print(Text(f"Project: {notes.project}"))
            asked: set[str] = set()
            known = list(topics)  # every topic asked or planned, so follow-ups do not repeat one
            added: set[str] = set()  # follow-ups, checked against earlier answers when they were added
            number = 0
            while topics:
                topic = topics.pop(0)
                said = "" if topic in added else self.already_settled(topic, notes)
                if said:
                    c.print(Text(f'Skipped "{topic}": you already said "{said}".', style="dim"))
                    continue
                number += 1
                total = number + len(topics)
                question = self.next_question(notes, topic, asked, f"writing question {number} of {total}")
                section(c, f"Question {number} of {total}", topic)
                own_words = self.answer(question, topic, notes)
                if own_words and len(added) < MAX_FOLLOW_UPS:
                    extra = self.follow_up(own_words, notes, known)
                    if extra:
                        added.add(extra)
                        known.append(extra)
                        topics.insert(0, extra)
        except _Finish:
            pass
        except (_Stop, KeyboardInterrupt):
            write = False
            c.print("\n[yellow]Interview stopped. No file was written.[/yellow]")
        except OllamaError as exc:
            self.ollama_ok = False
            c.print(Text(str(exc), style="bold red"))
        try:
            self.finish(notes, write)
        except KeyboardInterrupt:
            c.print("\n[yellow]Cancelled. No file was written.[/yellow]")
        finally:
            self.release_model()

    def finish(self, notes: Notes, write: bool) -> None:
        c = self.console
        if not notes:
            if write:
                c.print("[dim]Nothing was decided, so there is nothing to write.[/dim]")
            return
        section(c, "Your decisions")
        for line in notes.lines():
            c.print(Text(line))
        written = None
        try:
            written = self.write_file(notes) if write else None
        finally:
            self.remember(notes, written)
        where = f"They are in {written}." if written else "They are only in this chat."
        c.print(Text(f"{where} No project code has been written. Type /plan for a detailed plan.", style="green"))

    def digest(self, how_to: Path | None) -> list[str]:
        if how_to is None or not self.ollama_ok:
            return []
        try:
            text = how_to.read_text(encoding="utf-8-sig", errors="replace")
            text = text[: max(1500, (self.app.config.num_ctx - 1000) * 3)]  # leave room for the reply
            data = self.ask_model(f"summarizing {how_to.name}", DIGEST_PROMPT, text, DIGEST_SCHEMA, 500)
        except (OSError, OllamaError) as exc:
            self.console.print(Text(f"No digest of {how_to.name}: {exc}", style="yellow"))
            return []
        raw = (data or {}).get("rules")
        rules = [one_line(r, 160).lstrip("-*0123456789. ") for r in raw] if isinstance(raw, list) else []
        rules = list(dict.fromkeys(r for r in rules if r))
        if not rules:
            self.console.print(Text(f"The model gave no usable digest, so the file only links to {how_to.name}.", style="yellow"))
        return rules[:8]

    def write_file(self, notes: Notes) -> str | None:
        """Write the guide after the user approves it. Returns its name, or None if it was not written."""
        root = self.app.config.workspace_root
        target = find_file(root, "AGENTS.md")
        spelled = re.search(r"\bagents\.md\b", self.idea, re.IGNORECASE)
        name = target.name if target else spelled.group(0) if spelled else "AGENTS.md"
        how_to = find_how_to(root)
        existing = None
        if target is not None:
            try:
                existing = target.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError) as exc:
                self.console.print(Text(f"{name} could not be read, so it was left alone: {exc}", style="red"))
                return None
        new_section = build_section(
            notes, how_to.name if how_to else "", self.digest(how_to), datetime.date.today().isoformat()
        )
        output = self.app.write_file(name, merge_section(existing, new_section))
        self.console.print(Text(output, style="red" if output.startswith("ERROR") else "dim"))
        return name if output.startswith(("OK", "No change")) else None

    def remember(self, notes: Notes, written: str | None) -> None:
        """Make the decisions known to later messages, through the rules or the chat history."""
        config = self.app.config
        in_rules = False
        if written:
            config.rules_text, config.rules_source = load_rules(config.workspace_root)
            in_rules = all(line.removeprefix("- OPEN: ").split(" (assume")[0] in config.rules_text for line in notes.lines())
            if config.rules_source.lower() == RULES_FILES[0]:
                self.console.print(f"[dim]{config.rules_source} is loaded as the project rules, not {written}.[/dim]")
        facts = f"The decisions are in {written}." if in_rules else "Decisions:\n" + "\n".join(notes.lines())
        self.app.messages += [
            {"role": "user", "content": f"Project: {notes.project}\nThe interview is over. {facts}\nDo not start coding until I ask."},
            {"role": "assistant", "content": "Understood. I will follow these decisions and wait for your first task."},
        ]


def run(app: "App", text: str) -> bool:
    if not app.interactive:
        app.console.print("[yellow]The interview needs a terminal where you can type answers. Start picocoder there and ask again.[/yellow]")
        return False
    Interview(app, text).run()
    return True
