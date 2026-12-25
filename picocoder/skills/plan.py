"""Plan skill: an outline first, then every step written on its own, saved as PLAN.md.

A small model runs out of reply length when it writes a whole plan at once. One step always fits.
Code checks each step (see plan_checks.py); a step with problems is written once more, and what is left is
marked in it. PLAN.md also works as a handover: picocoder adds the decisions and the instructions for the next agent.
"""

from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from rich.markdown import Markdown
from rich.text import Text

from picocoder.config import Config, find_file
from picocoder.skills.conflicts import NOTE
from picocoder.context_manager import OUTLINE_EXTENSIONS, get_repo_outline, iter_files
from picocoder.display import section
from picocoder.llm import OllamaError
from picocoder.skills.base import STRING, SkillRun, clean_list, find_how_to, json_object, one_line, text_list
from picocoder.skills.plan_checks import PackageLookup, PlanChecker, tidy_command
from picocoder.skills.safety_checks import facts

if TYPE_CHECKING:
    from picocoder.main import App

PLAN_FILE = "PLAN.md"
MIN_STEPS, MAX_STEPS = 6, 10
CHAT_MAX_CHARS = 1600
DECISIONS_MAX_CHARS = 1200  # of the decisions that the shortened rules text lost
STEP_TOKENS = 800
CHARS_PER_TOKEN = 3.2  # a little low on purpose, so a prompt always fits
STEP_EXTRAS_CHARS = 3900  # the outline, earlier steps and a first version that a step prompt adds to the background

# -- trigger ---------------------------------------------------------------------------------

_MAKE = r"(?:give|make|create|write|show|draft|prepare|generate|produce|provide|need|want|have|see)"
# "a hand over prompt" or "handover text" is text for the chat, not PLAN.md
_THING = (r"(?:(?:detailed|implementation|step[- ]by[- ]step|development|project)\s+(?:\w+\s+)?plan"
          r"|hand[- ]?(?:over|off)(?!\s+(?:prompts?|text|messages?|notes?|summary|paragraph)\b))\b")
_TRIGGER = re.compile(
    rf"\b{_MAKE}\b(?:\s+[\w'-]+){{0,4}}?\s+{_THING}"
    rf"|^\W*{_THING}"
    r"|\b(?:proceed|continue|go)\s+(?:with|to)\s+(?:the\s+|a\s+)?detailed\s+(?:\w+\s+)?plan\b",
    re.IGNORECASE,
)
_USES_A_PLAN = re.compile(
    r"\b(?:based on|follow(?:ing)?|according to|per|from|using|execute|implement|approved?|update|fix|in|of)\s+"
    rf"(?:the|this|that|your|our|my)\s+{_THING}"
    rf"|\b(?:don'?t|do not|without|no need)\b[^.?!\n]{{0,30}}{_THING}",
    re.IGNORECASE,
)


def matches(text: str) -> bool:
    """True when the user asks for a plan or a handover to be written, not when one is only mentioned."""
    return bool(_TRIGGER.search(text)) and not _USES_A_PLAN.search(text)


# -- what the model is asked for ---------------------------------------------------------------

OUTLINE_SCHEMA = json_object(steps=text_list(MIN_STEPS, MAX_STEPS))
STEP_SCHEMA = json_object(
    actions=text_list(3, 7), new_files=text_list(0, 6), changed_files=text_list(0, 6), commands=text_list(0, 4),
    check=STRING, watch_out=text_list(1, 3),
)
OUTLINE_PROMPT = (
    "You plan a software project. steps: the build steps in order, each a short title under 10 words that starts with "
    "a verb. Cover everything the decisions ask for, then testing and deployment. Follow the decisions. The framework is "
    "the one the project description names, whatever the folder is called. Reply in JSON."
)
STEP_PROMPT = (
    "You write one step of an implementation plan for a developer who knows nothing about the project. "
    "Cover only this step, not the others. actions: concrete things to do, in order, with names and settings. "
    "new_files: paths of files this step creates. changed_files: paths of files that exist already and this step changes. "
    "commands: exact commands to install, build, run or test, only ones you are sure exist. Never write or edit files with commands. "
    "check: how to verify that this step works. watch_out: edge cases or security risks. "
    "Follow the decisions. Use short sentences. Reply in JSON."
)
_NOT_A_STEP = re.compile(r"^(?:exclude|skip|omit|leave out|avoid|do not|don'?t|no )\b", re.IGNORECASE)

_COMMAND = re.compile(r"^(?:npm|npx|ng|node|aws|amplify|git|pip|python|cd|mkdir|dotnet|docker|yarn|pnpm)\s", re.IGNORECASE)
_OWN_NOTE = re.compile(r"The plan (?:is in|was shown)|I ran /build")  # these made a new plan tell the reader to read the old one
_LOOKS_ONLY = re.compile(r"^(?:inspect|review|analy[sz]e|examine|assess|audit|explore|understand|study|investigate)\b", re.IGNORECASE)
_CREATES_PROJECT = re.compile(
    r"^(?:create|initiali[sz]e|set ?up|scaffold|generate|bootstrap|install|start)\b.*\b(?:angular\b.*\b(?:project|workspace|app(?:lication)?)|project|workspace|cli)\b",
    re.IGNORECASE,
)
ANGULAR_MAJOR = 19  # the version of Frederic's other apps; a global `ng` can be much older
_HOSTING = re.compile(r"\b(?:host(?:ed|ing)?|deploy\w*|publish\w*|release\w*)\b", re.IGNORECASE)
DEPLOY_STEP = "Deploy the application to the chosen host"


@dataclass
class Step:
    title: str
    actions: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)  # new ones
    changes: list[str] = field(default_factory=list)  # files that exist before this step
    commands: list[str] = field(default_factory=list)
    check: str = ""
    watch_out: list[str] = field(default_factory=list)
    check_first: list[str] = field(default_factory=list)  # what the checks found and the rewrite did not solve
    unsafe: list[str] = field(default_factory=list)  # reasons why /build refuses this step

    def body(self) -> str:
        if not self.actions:
            return "_Not written yet. Ask picocoder for this step._"
        out = [f"{i}. {a}" for i, a in enumerate(self.actions, 1)]
        if self.check_first:
            out = ["**Check first** (found by picocoder):"] + [f"- {p}" for p in self.check_first] + [""] + out
        if self.unsafe:
            out = ["**Unsafe** (picocoder will not build this step until it is changed):"] + [f"- {p}" for p in self.unsafe] + [""] + out
        for label, files in (("New files", self.files), ("Files to change", self.changes)):
            if files:
                out += ["", f"**{label}:** " + ", ".join(f"`{f.replace('`', '')}`" for f in files)]
        if self.commands:
            out += ["", "**Commands:**", "```powershell", *[c.strip("`") for c in self.commands], "```"]
        if self.check:
            out += ["", f"**Check:** {self.check}"]
        if self.watch_out:
            out += ["", "**Watch out:**"] + [f"- {w}" for w in self.watch_out]
        return "\n".join(out)

    def as_json(self, wrong: list[str]) -> str:
        """The step without its wrong parts: the model repeats a wrong command that it sees again."""
        def right(items: list[str]) -> list[str]:
            return [i for i in items if not any(w in i for w in wrong)]
        return json.dumps({"actions": right(self.actions), "new_files": right(self.files), "changed_files": right(self.changes),
                           "commands": right(self.commands), "check": "".join(right([self.check]))}, ensure_ascii=False)


def clean_outline(data: dict[str, Any] | None) -> list[Step]:
    titles = [re.sub(r"^(?:step\s*)?\d+\s*[.:)-]\s*", "", t, flags=re.IGNORECASE) for t in clean_list((data or {}).get("steps"), 100)]
    return [Step(t.strip(" .")) for t in dict.fromkeys(titles) if t and not _NOT_A_STEP.match(t)][:MAX_STEPS]


def has_code(root: Path) -> bool:
    """False for a folder with only notes, where a plan must create the project first."""
    return (root / "package.json").exists() or next(iter(iter_files(root, OUTLINE_EXTENSIONS - {".md"})), None) is not None


def create_angular(root: Path) -> Step:
    """The first step in an empty folder, written by code: the model planned around a project that was not there."""
    name = re.sub(r"[^a-z0-9]+", "-", root.name.lower()).strip("-")
    name = name if name[:1].isalpha() else f"app-{name}".rstrip("-")
    return Step(
        f"Create the Angular {ANGULAR_MAJOR} project",
        actions=["Run the command below. It creates the project in this folder, next to your notes, and installs its packages."],
        commands=[f"npx -y @angular/cli@{ANGULAR_MAJOR} new {name} --directory . --defaults"],
        check="`npm run build` ends without errors.",
        watch_out=["The download can take several minutes."],
    )


def start_empty(steps: list[Step], first: Step | None) -> list[Step]:
    """Steps for a folder without code: nothing to inspect, and the project is created once."""
    steps = [s for s in steps if not _LOOKS_ONLY.match(s.title)]
    if first is None:
        return steps
    return [first, *(s for s in steps if not _CREATES_PROJECT.match(s.title))][:MAX_STEPS]


def add_deployment(steps: list[Step], rules: str) -> None:
    """The model sometimes leaves deployment out although the user decided where to host."""
    decided = any(_HOSTING.search(line) for line in rules_part(rules, "Decisions"))
    if decided and not any(_HOSTING.search(s.title) for s in steps):
        steps.append(Step(DEPLOY_STEP))


def fill_step(step: Step, data: dict[str, Any] | None) -> bool:
    """Put the model's detail into `step`. False when there is nothing usable."""
    data = data or {}
    actions = [re.sub(r"^\d+\s*[.)]\s*", "", a) for a in clean_list(data.get("actions"), 300)]
    if not actions:
        return False
    step.actions = actions
    step.files, step.changes = (
        [f for f in (re.sub(r"\s*\([^)]*\)$", "", f) for f in clean_list(data.get(key), 120)) if f and not _COMMAND.match(f)]
        for key in ("new_files", "changed_files")
    )
    step.commands = [part for c in clean_list(data.get("commands"), 600) for part in tidy_command(c)]
    step.check = one_line(data.get("check"), 300)
    step.watch_out = clean_list(data.get("watch_out"), 200)
    return True


def full_rules(config: Config) -> str:
    """The rules file and AGENTS.md as written. The text in the system prompt is shortened and can miss decisions."""
    texts = []
    for path in dict.fromkeys(find_file(config.workspace_root, n) for n in (config.rules_source, "AGENTS.md") if n):
        try:
            texts.append(path.read_text(encoding="utf-8-sig", errors="replace") if path else "")
        except OSError:
            pass
    return "\n".join(t for t in texts if t) or config.rules_text


def rules_part(rules: str, heading: str) -> list[str]:
    """The bullet lines below a heading of AGENTS.md that starts with `heading`."""
    out, inside = [], False
    for line in rules.splitlines():
        if line.startswith("#"):
            inside = line.lstrip("# ").lower().startswith(heading.lower())
        elif inside and line.startswith("- "):
            out.append(line)
    return list(dict.fromkeys(out))


def build_plan(project: str, steps: list[Step], rules: str, read_first: list[str], model: str, today: str) -> str:
    out = [f"# Plan: {project}", "", f"Written by picocoder with {model} on {today}. A small model wrote the steps: check every "
           "command, package name and setting before using it.", "", "## Handover: start here"]
    if read_first:
        out.append("- Read first: " + ", ".join(f"`{n}`" for n in read_first) + ".")
    out += [
        "- Work on one step at a time, in order. Say what you will change and wait for approval before changing files.",
        "- After a step, do its check, then mark it `[x]`.",
        "- If a step conflicts with a decision, the decision wins. If something is unclear, ask.",
    ]
    if any(step.check_first for step in steps):
        out.append("- Some steps start with **Check first**: solve those points before you work on the step.")
    for heading, title in (("Decisions", "Decisions"), ("Open questions", "Open questions (ask before building these)")):
        lines = rules_part(rules, heading)
        if lines:
            out += ["", f"## {title}", *lines]
    out += ["", "## Steps"]
    for i, step in enumerate(steps, 1):
        out += ["", f"### [ ] {i}. {step.title}", "", step.body()]
    return "\n".join(out) + "\n"


def step_lines(content: str) -> list[str]:
    """ "1. Title (lines 20-41)" for each step, so a later message can read only the step it needs."""
    lines = content.splitlines()
    starts = [i for i, line in enumerate(lines, 1) if re.match(r"### \[ \] \d+\. ", line)]
    ends = [s - 2 for s in starts[1:]] + [len(lines)]
    return [f"{lines[s - 1][8:]} (lines {s}-{e})" for s, e in zip(starts, ends)]


# -- the run -----------------------------------------------------------------------------------------

class PlanRun(SkillRun):
    temperature = 0.0  # at 0.2 commands had typos such as "cd my:gallery"

    def __init__(self, app: "App", request: str):
        super().__init__(app)
        self.request = one_line(request, 1200)
        self.rules = full_rules(app.config)
        self.decisions = rules_part(self.rules, "Decisions")
        self.lookup = PackageLookup()
        self.checker = PlanChecker(app.config.workspace_root, self.decisions, self.lookup, about=f"{self.rules}\n{self.request}")

    def background(self) -> str:
        """Everything the model needs to know, short enough to leave room for a step."""
        config = self.app.config
        room = int((config.num_ctx - STEP_TOKENS - 350) * CHARS_PER_TOKEN) - STEP_EXTRAS_CHARS
        parts = [config.rules_text] if config.rules_text else []
        lost = "\n".join(d for d in self.decisions if d not in config.rules_text)
        if lost:
            parts.append(f"Decisions:\n{lost[:DECISIONS_MAX_CHARS]}")
        known = facts("\n".join([*parts, self.request]))
        if known:
            parts.append(known)
        request = f"The user's request: {self.request}" if self.request else ""
        room -= sum(map(len, parts)) + len(request)
        code = OUTLINE_EXTENSIONS - {".md"}
        if next(iter(iter_files(config.workspace_root, code)), None) is not None:
            outline = get_repo_outline(config.workspace_root, max_tokens=300, workspace_root=config.workspace_root)
            parts.append("Existing files:\n" + outline)
            room -= len(outline)
        said = [one_line(m.get("content"), 800) for m in self.app.messages[1:]
                if m.get("role") == "user" and not _OWN_NOTE.match(str(m.get("content")))]
        keep = min(CHAT_MAX_CHARS, room)
        chat = "\n".join(f"- {s}" for s in said)[-keep:] if keep > 100 else ""
        if chat:
            parts.append(f"What the user said earlier:\n{chat}")
        return "\n\n".join(p for p in [*parts, request] if p)

    def run(self) -> bool:
        c = self.console
        if not self.request and not self.rules and len(self.app.messages) < 2:
            if self.app.interactive:
                self.request = one_line(self.app.safety.ask("What should the plan be for?> "), 1200)
            if not self.request:
                c.print("[dim]Nothing to plan yet. Use /plan <what to build>, or /interview first.[/dim]")
                return False
        steps: list[Step] = []
        stopped = False
        try:
            self.choose_model()
            section(c, "Plan", self.model)
            c.print(
                "[dim]The outline comes first, then one step at a time. Ctrl+C stops and keeps the finished steps. "
                "Nothing is saved until you approve it.[/dim]"
            )
            background = self.background()
            root, first = self.app.config.workspace_root, None
            if not has_code(root):
                if re.search(r"\bangular\b", background, re.IGNORECASE):
                    first = create_angular(root)
                    background += (f"\n\nThe folder has no code yet. Step 1 creates an Angular {ANGULAR_MAJOR} project: src/main.ts, "
                                   "src/app/app.component.ts, app.config.ts and app.routes.ts, with standalone components and no app.module.ts. "
                                   "Do not plan that step again.")
                else:
                    background += "\n\nThe folder has no code yet. The first step creates the project."
            for _ in range(2):
                steps = clean_outline(self.ask_model("planning the steps", OUTLINE_PROMPT, background, OUTLINE_SCHEMA, 400))
                if not has_code(root):
                    steps = start_empty(steps, first)
                if len(steps) >= 3:
                    break
            if len(steps) < 3:
                c.print("[yellow]The model gave no usable outline. Try again, or describe the project in more detail.[/yellow]")
                return False
            add_deployment(steps, self.rules)
            listing = "\n".join(f"{i}. {s.title}" for i, s in enumerate(steps, 1))
            c.print(Text(listing))
            for i, step in enumerate(steps, 1):
                self.write_step(i, step, steps, f"{background}\n\nAll steps:\n{listing}{self.earlier(steps[:i - 1])}")
        except KeyboardInterrupt:
            c.print("\n[yellow]Stopped. The finished steps are kept.[/yellow]")
            stopped = True
        except OllamaError as exc:
            c.print(Text(str(exc), style="bold red"))
        finally:
            self.lookup.close()
            self.release_model()
        if not any(s.actions for s in steps):
            c.print("[dim]No step was finished, so there is nothing to save.[/dim]")
            return False
        self.save(steps, ask=stopped)
        return True

    @staticmethod
    def earlier(steps: list[Step]) -> str:
        """What the finished steps create and run, so that a step neither repeats nor contradicts them."""
        files = ", ".join(f for s in steps for f in s.files)
        commands = "; ".join(one_line(c, 80) for s in steps for c in s.commands)
        out = f"\nFiles they create: {files[-300:]}" if files else ""
        out += f"\nCommands they run: {commands[:300]}" if commands else ""
        return f"\n\nEarlier steps are done. Do not repeat them.{out}" if out else ""

    def write_step(self, number: int, step: Step, steps: list[Step], prompt: str) -> None:
        for _ in range(0 if step.actions else 2):  # a step that code wrote is complete
            reply = self.ask_model(
                f"writing step {number} of {len(steps)}", STEP_PROMPT, f"{prompt}\n\nWrite step {number}: {step.title}", STEP_SCHEMA, STEP_TOKENS
            )
            if fill_step(step, reply):
                self.check_step(number, step, prompt)
                break
        else:
            self.checker.learn(step)
        section(self.console, f"Step {number} of {len(steps)}", step.title)
        self.console.print(Markdown(step.body()))

    def check_step(self, number: int, step: Step, prompt: str) -> None:
        """Check a step, have it written once more when code found problems, and keep the better version."""
        step.check_first = ["The checks of this step were interrupted."]
        self.checker.sort_files(step)
        report = self.checker.check(step)
        step.check_first, step.unsafe = report.lines(), report.unsafe
        if report.problems:
            self.console.print(Text(f"Step {number} has problems, so it is written once more:", style="yellow"))
            self.console.print(Text("\n".join(f"- {p}" for p in report.problems), style="dim"))
            found = "\n".join(f"- {one_line(p, 220)}" for p in report.problems[:6])
            again = Step(step.title)
            reply = self.ask_model(
                f"correcting step {number}", STEP_PROMPT,
                f"{prompt}\n\nThe right parts of step {number}:\n{step.as_json(report.wrong)[:2000]}\n\n"
                f"These parts were wrong and are removed:\n{found}\n\n"
                f"Write the whole step {number} without the wrong parts: {step.title}",
                STEP_SCHEMA, STEP_TOKENS,
            )
            if fill_step(again, reply):
                self.checker.sort_files(again)
                second = self.checker.check(again)
                if second.weight() < report.weight():
                    again.check_first, again.unsafe = second.lines(), second.unsafe
                    vars(step).update(vars(again))
        self.checker.learn(step)

    def save(self, steps: list[Step], ask: bool = False) -> None:
        """Write PLAN.md. `ask`: the user stopped the plan, so saving asks even when edits are auto-approved."""
        config = self.app.config
        root = config.workspace_root
        existing, how_to, agents = find_file(root, PLAN_FILE), find_how_to(root), find_file(root, "AGENTS.md")
        m = re.search(r"^Project:\s*(.+)$", self.rules, re.MULTILINE)
        project = one_line(m.group(1) if m else self.request.split(NOTE)[0] or root.name, 160)
        content = build_plan(
            project, steps, self.rules, [p.name for p in (how_to, agents) if p], self.model, datetime.date.today().isoformat()
        )
        name = existing.name if existing else PLAN_FILE
        section(self.console, "Save the plan")
        auto = config.auto_approve_edits
        if ask and auto:
            self.console.print(Text("You stopped the plan, so saving asks, whatever the auto mode.", style="yellow"))
            config.auto_approve_edits = False
        try:
            output = self.app.write_file(name, content)
        finally:
            if auto:
                config.auto_approve_edits = True
        self.console.print(Text(output, style="red" if output.startswith("ERROR") else "dim"))
        unfinished = sum(not s.actions for s in steps)
        if unfinished:
            self.console.print(f"[yellow]{unfinished} step(s) are not written yet.[/yellow]")
        marked = [str(i) for i, s in enumerate(steps, 1) if s.check_first]
        if marked:
            self.console.print(f"[yellow]Look at the points under \"Check first\" in step {', '.join(marked)}.[/yellow]")
        unsafe = [str(i) for i, s in enumerate(steps, 1) if s.unsafe]
        if unsafe:
            self.console.print(f"[bold red]Unsafe: step {', '.join(unsafe)}. The reason is in the plan, and /build refuses it until it is changed.[/bold red]")
        if output.startswith(("OK", "No change")):
            note = f"The plan is in {name}. To work on a step, read only its lines:\n" + "\n".join(step_lines(content))
            self.console.print(Text(
                f"{name} is also your handover: give it to another agent, or type /build and I do it step by step.", style="green"))
        else:
            note = "The plan was shown but not saved. Its steps:\n" + "\n".join(f"{i}. {s.title}" for i, s in enumerate(steps, 1))
        self.app.messages += [
            {"role": "user", "content": f"{note}\nDo not start until I name a step."},
            {"role": "assistant", "content": "Understood. Tell me which step to start with."},
        ]


def run(app: "App", text: str) -> bool:
    return PlanRun(app, text).run()
