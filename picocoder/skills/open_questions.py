"""Open questions already written in a project's notes: found and written back by code, never by the model.

/interview asks them one at a time. The answers go back into the line each question came from
(`- [ ] q` becomes `- [x] q - decided <date>: answer`) and into AGENTS.md, so the notes stay the truth.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from picocoder.config import find_file
from picocoder.tools import read_text

START_MARK, END_MARK = "<!-- picocoder:interview:start -->", "<!-- picocoder:interview:end -->"
MAX_QUESTIONS = 20
SUMMARY_CHARS = 600

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_OPEN_HEADING = re.compile(r"\bopen\s+questions?\b", re.IGNORECASE)
_ITEM = re.compile(r"^(\s*)[-*+]\s+(?:\[([ xX])\]\s+)?(.*\S)\s*$")
_DEFAULT_DASH = re.compile(r"\s+[-\u2013\u2014]+\s*assumed default:\s*(.+)$", re.IGNORECASE)
_DEFAULT_PAREN = re.compile(r"\s*\((?:assumed default|assume):\s*(.+)\)\s*$", re.IGNORECASE)
_TLDR = re.compile(r"^\s{0,3}#{1,6}\s+(?:tl;?dr|summary)\b", re.IGNORECASE)
_NAMED_MD = re.compile(r"[\w./\\-]+\.md\b", re.IGNORECASE)


@dataclass
class OpenQuestion:
    path: Path  # the file it came from
    name: str  # that file, relative to the project folder, with forward slashes
    index: int  # 0-based line number
    line: str  # the line exactly as it was read
    text: str  # the question, without its checkbox or default
    default: str  # the default the notes already assume, or ""
    in_own_section: bool  # inside picocoder's own section of AGENTS.md
    copies: list["OpenQuestion"] = field(default_factory=list)  # the same question in other places, answered together

    def places(self) -> list["OpenQuestion"]:
        return [self, *self.copies]


@dataclass
class NotesFile:
    path: Path
    name: str
    text: str  # as read, normalized to \n


def _contexts_dir(root: Path) -> Path | None:
    try:
        return next((p for p in sorted(root.iterdir()) if p.is_dir() and p.name.lower() == "contexts"), None)
    except OSError:
        return None


def notes_files(root: Path, words: str = "") -> list[Path]:
    """The files named in `words` when they exist in the project, else AGENTS.md and contexts/*.md."""
    named: list[Path] = []
    for spelled in _NAMED_MD.findall(words or ""):
        candidate = (root / spelled.replace("\\", "/")).resolve()
        if not candidate.is_file():
            folder = _contexts_dir(root)
            candidate = (folder / Path(spelled).name).resolve() if folder else candidate
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            continue
        if candidate.is_file() and candidate not in named:
            named.append(candidate)
    if named:
        return named
    files = [p for p in [find_file(root, "AGENTS.md")] if p is not None]
    folder = _contexts_dir(root)
    if folder is not None:
        try:
            files += sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".md")
        except OSError:
            pass
    return files


def split_default(item: str) -> tuple[str, str]:
    """('question', 'assumed default') from one list item's text."""
    m = _DEFAULT_DASH.search(item)
    if m:
        return item[: m.start()].strip(), m.group(1).strip()
    m = _DEFAULT_PAREN.search(item)
    if m:
        return item[: m.start()].strip(), m.group(1).strip()
    return item.strip(), ""


def parse(file: NotesFile) -> list[OpenQuestion]:
    """The unticked list items under every heading that says "Open questions"."""
    out: list[OpenQuestion] = []
    in_open = own = False
    for i, line in enumerate(file.text.split("\n")):
        if START_MARK in line:
            own = True
        if END_MARK in line:
            own = False
        heading = _HEADING.match(line)
        if heading:
            in_open = bool(_OPEN_HEADING.search(heading.group(2)))
            continue
        item = _ITEM.match(line)
        if not in_open or not item or item.group(2) in ("x", "X"):
            continue
        text, default = split_default(item.group(3))
        if re.search(r"\w", text):
            out.append(OpenQuestion(file.path, file.name, i, line, text, default, own))
    return out


def read_notes(root: Path, words: str = "") -> tuple[list[NotesFile], list[OpenQuestion]]:
    """The notes files and their open questions, each question once, in file order."""
    files: list[NotesFile] = []
    questions: list[OpenQuestion] = []
    seen: dict[str, OpenQuestion] = {}
    for path in notes_files(root, words):
        try:
            text, _ = read_text(path)
        except OSError:
            continue
        path = path.resolve()
        name = path.relative_to(root.resolve()).as_posix()
        file = NotesFile(path, name, text)
        files.append(file)
        for q in parse(file):
            key = " ".join(re.findall(r"\w+", q.text.lower()))
            first = seen.get(key)
            if first is None:
                seen[key] = q
                questions.append(q)
            else:
                first.copies.append(q)
                first.default = first.default or q.default
    return files, questions


def summary(text: str) -> str:
    """The TL;DR (or first paragraph) of a notes file, for the model's prompt."""
    lines = text.split("\n")
    start = next((i + 1 for i, line in enumerate(lines) if _TLDR.match(line)), None)
    body: list[str] = []
    for line in lines[start:] if start is not None else lines:
        if _HEADING.match(line):
            if body:
                break
            continue
        if line.strip():
            body.append(line.strip())
        elif body:
            break
    return " ".join(body)[:SUMMARY_CHARS]


def decided_line(q: OpenQuestion, answer: str, today: str) -> str:
    indent = _ITEM.match(q.line).group(1) if _ITEM.match(q.line) else ""
    return f"{indent}- [x] {q.text} - decided {today}: {answer}"


def _add_decisions(text: str, decisions: list[str], today: str) -> str:
    """Put decision lines into picocoder's own section: under its Decisions heading, or a new one."""
    lines = text.split("\n")
    start = next((i for i, line in enumerate(lines) if START_MARK in line), None)
    end = next((i for i, line in enumerate(lines) if END_MARK in line and start is not None and i > start), None)
    block = [f"- {d}" for d in decisions]
    if start is None or end is None:
        section = [START_MARK, f"## Decisions ({today})", *block, END_MARK]
        body = text.rstrip("\n")
        return (body + "\n\n" if body else "# Guide for agents\n\n") + "\n".join(section) + "\n"
    headings = [i for i in range(start, end) if re.match(r"^\s{0,3}##\s+Decisions\b", lines[i])]
    if headings and today in lines[headings[-1]]:  # today's list: add to it
        insert = headings[-1] + 1
        while insert < end and _ITEM.match(lines[insert]):
            insert += 1
        new = block
    else:  # a new dated list, after the last one (or at the end of the section)
        insert = end
        if headings:
            insert = headings[-1] + 1
            while insert < end and _ITEM.match(lines[insert]):
                insert += 1
        new = ["", f"## Decisions ({today})", *block]
        if insert > 0 and not lines[insert - 1].strip():
            new = new[1:]
    return "\n".join(lines[:insert] + new + lines[insert:])


def apply_answers(file: NotesFile, answers: list[tuple[OpenQuestion, str]], today: str, agents: bool) -> str:
    """The file's new text: answered lines ticked (or moved, in picocoder's own section) and, for AGENTS.md, the decisions added."""
    lines = file.text.split("\n")
    drop: set[int] = set()
    for q, answer in [(place, answer) for asked, answer in answers for place in asked.places()]:
        if q.path != file.path or q.index >= len(lines) or lines[q.index] != q.line:
            continue
        if q.in_own_section:
            drop.add(q.index)
        else:
            lines[q.index] = decided_line(q, answer, today)
    text = "\n".join(line for i, line in enumerate(lines) if i not in drop)
    text = re.sub(r"\n(##[^\n]*\bOpen questions\b[^\n]*)\n(?=\s*(?:##|" + re.escape(END_MARK) + "))", "\n", text, flags=re.IGNORECASE) \
        if drop else text
    if agents and answers:
        text = _add_decisions(text, [f"{q.text.rstrip('?').strip()}: {answer}" for q, answer in answers], today)
    return text
