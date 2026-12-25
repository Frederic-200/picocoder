"""Build PLAN.md step by step. Code picks the step, asks before each command and has the model write one file at a time.

A small model that is told to "follow the plan" reads the plan and answers "Understood". It can write one named
file, and partly repair it from build errors. So everything else is done here.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from rich.text import Text

from picocoder.command_safety import LONG_TIMEOUT
from picocoder.config import DEFAULT_MODEL, auto_label, find_file
from picocoder.context_manager import OUTLINE_EXTENSIONS, iter_files
from picocoder.display import section
from picocoder.intent import is_question_only
from picocoder.llm import OllamaError
from picocoder.skills.base import STRING, SkillRun, json_object, one_line
from picocoder.skills.plan import CHARS_PER_TOKEN, PLAN_FILE, Step, full_rules, rules_part
from picocoder.skills.plan_checks import REAL_PACKAGES, WRITES_FILE, PackageLookup, PlanChecker, packages_in, words
from picocoder.skills.safety_checks import SafetyCheck, facts
from picocoder.skills.type_facts import Fact, TypeFacts, library_facts
from picocoder.tools import read_text, truncate_output, write_text

if TYPE_CHECKING:
    from picocoder.main import App

COMMAND_TIMEOUT = LONG_TIMEOUT  # creating a project or installing packages takes minutes
MAX_REPAIRS = 2
EXTRA_REPAIRS = 1  # only when every repair so far left fewer errors
MAX_LINES = 120  # a small model loses parts of a longer file when it writes it again
FILE_TOKENS = 1700
MAX_BROKEN_FILES = 3
BUILD_KEY = "build"
STOP_FILE = "build-stop.md"  # in .picocoder, which git ignores
SHOWN_ERRORS = 3  # on screen; the hand-off file has up to 8

# -- trigger ---------------------------------------------------------------------------------------------

_LETS = r"(?:(?:please|now|ok(?:ay)?|let'?s)[\s,]+)*"
_WHOLE = re.compile(
    rf"^\W*{_LETS}(?:start|next(?:\s+step)?|(?:do|start|build|implement|run|continue)\s+(?:with\s+)?(?:the\s+)?(?:next\s+step|step\s+\d+))"
    r"(?:\s+(?:of|in|from)\s+(?:the\s+)?plan(?:\.md)?)?(?:\s+(?:please|now))?\W*$", re.IGNORECASE,
)
_PART = re.compile(
    r"\b(?:start|begin|continue|proceed|resume)\b(?:\s+(?:with|on|to))?(?:\s+(?:the|this|your|our))?\s+(?:implement\w*|coding|plan|build(?:ing)?)\b"
    r"|\b(?:implement|build|execute|follow)\s+(?:the|this|our|my)\s+plan\b", re.IGNORECASE,
)
_NOT_NOW = re.compile(r"\b(?:don'?t|do not|not|never|before|after|until|without)\b", re.IGNORECASE)


def matches(text: str) -> bool:
    """True when the message asks to carry out the plan. The caller checks that there is one."""
    if _WHOLE.match(text):
        return True
    return len(text.split()) <= 15 and bool(_PART.search(text)) and not _NOT_NOW.search(text) and not is_question_only(text)


def has_plan(app: "App") -> bool:
    return find_file(app.config.workspace_root, PLAN_FILE) is not None


# -- reading PLAN.md -----------------------------------------------------------------------------------------

_HEADING = re.compile(r"^### \[( |x|X)\] (\d+)\. (.+)$")
_LABEL = re.compile(r"\*\*(New files|Files to change|Commands|Check first|Check|Watch out|Unsafe)\b[^*]*\*\*\s*(.*)$")


@dataclass
class PlanStep:
    number: int
    done: bool
    line: int  # of its heading, counted from 0
    step: Step


def parse_plan(text: str) -> list[PlanStep]:
    """The steps of a PLAN.md that picocoder wrote, also after the user changed it."""
    steps: list[PlanStep] = []
    part, in_code = "", False
    for i, line in enumerate(text.splitlines()):
        heading = _HEADING.match(line)
        if heading:
            steps.append(PlanStep(int(heading[2]), heading[1] != " ", i, Step(heading[3].strip())))
            part, in_code = "actions", False
            continue
        if line.startswith(("## ", "# ")) and not in_code:
            part = ""
        if not steps or not part:
            continue
        step, line = steps[-1].step, line.strip()
        if line.startswith("```"):
            in_code = not in_code
        elif in_code:
            if line and part == "commands":
                step.commands.append(line)
        elif m := _LABEL.match(line):
            part = "commands" if m[1] == "Commands" else "other"
            if m[1] in {"New files", "Files to change"}:
                names = re.findall(r"`([^`]+)`", m[2]) or [n.strip() for n in m[2].split(",") if n.strip()]
                (step.files if m[1] == "New files" else step.changes).extend(names)
            elif m[1] == "Check":
                step.check = m[2]
        elif m := re.match(r"\d+\.\s+(.+)$", line):
            step.actions.append(m[1])
    return steps


# -- commands --------------------------------------------------------------------------------------------------

_KEEPS_RUNNING = re.compile(
    r"^(?:ng (?:serve|s|dev)|npm (?:start|run (?:start|serve|dev|watch|preview))|npx (?:vite|http-server|serve))\b|--watch(?!=false)\b", re.IGNORECASE
)
# Commands that ask questions or for keys, and ones that send code away: those are for the user.
_FOR_USER = re.compile(
    r"^(?:aws (?:configure|sso)|ng (?:add|e2e|deploy)|amplify (?:init|add|configure|push|publish)|npm (?:login|adduser|publish)|git push|(?:firebase|vercel|netlify) login)\b", re.IGNORECASE
)
_BUILDS = re.compile(r"^(?:ng (?:build|b)|npm run build|npx (?:ng build|tsc|ngc))\b", re.IGNORECASE)
_NG_TEST = re.compile(r"^(?:npm (?:run )?test|(?:npx )?ng (?:test|t))\b(?!.*--watch=false)", re.IGNORECASE)
_AFTER_FILES = re.compile(r"\b(?:test|lint|deploy|publish|push|sync|cp|e2e|invoke)\b", re.IGNORECASE)
_CLOUD = frozenset("aws amplify cdk sam serverless terraform vercel netlify firebase az gcloud".split())


def quoted(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


# -- files ---------------------------------------------------------------------------------------------------------

_TEXT_FILE = re.compile(
    r"\.(?:ts|tsx|js|jsx|mjs|cjs|html|css|scss|sass|less|json|md|py|ya?ml|toml|txt|sql|sh|ps1|cs|java|go|rs)$", re.IGNORECASE
)
_BY_COMMAND = re.compile(r"(?:^|/)(?:package(?:-lock)?\.json|angular\.json|yarn\.lock|pnpm-lock\.yaml)$")
_ENV_FILE = re.compile(r"(?:^|/)\.env(?:\.[\w-]+)*$")
_START_PAGE = re.compile(r"Congratulations! Your app is running|The content below is only a placeholder", re.IGNORECASE)
_LEFT_OUT = re.compile(
    r"(?://|#|/\*|<!--)\s*(?:\.\.\.|(?:your|the rest|rest of|existing|other|previous|remaining|implement\w*)\b[^\n]{0,40}"
    r"\b(?:code|methods?|logic|here|unchanged|imports?)\b)", re.IGNORECASE,
)
_NAMES = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?(?:abstract\s+)?(?:async\s+)?(?:class|interface|function|const|type|enum)|def|class|function)\s+(\w+)"
    r"|^\s{2,}(?:(?:public|private|protected|async|static)\s+)*(\w+)\s*\([^)\n]*\)\s*(?::[^{\n]+)?\{", re.MULTILINE,
)
_NOT_NAMES = frozenset("if for while switch catch constructor function return".split())
_SETTINGS_FILE = re.compile(r"config|export|environment|settings", re.IGNORECASE)
_SAMPLE_VALUE = re.compile(r"['\"][^'\"\n]*(?:\byour[-_ ]|example|x{4,}|placeholder|\bmy-)[^'\"\n]*['\"]", re.IGNORECASE)
_NO_ENV = re.compile(r"\bprocess\.env\b|\bimport\.meta\.env\b")
_OLD_AMPLIFY = re.compile(r"import\s*\{[^}]*\b(?:Auth|Storage)\b[^}]*\}\s*from\s*['\"]aws-amplify['\"]|\bAmplify\.(?:Auth|Storage)\b")
_IMPORTS = re.compile(r"\bfrom\s+['\"]((?:@[\w.-]+/)?[\w][\w.-]*)")
_STYLE_LINK = re.compile(r"styleUrls?\s*:\s*\[?\s*['\"](\./[\w./-]+\.(?:css|scss|sass|less))['\"]")
_ERROR = re.compile(r"^(?:\W*(?:ERROR|Error)\W*)?((?:[A-Za-z]:)?[\w@./\\-]+\.(?:ts|html|css|scss))[:(](\d+)[:,](\d+)\)?[\s:-]*(.+)$", re.MULTILINE)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_LINE_NO = re.compile(r"^L\d+\*?: ?")  # how a file is shown to the model for a repair
_ERROR_LINE = re.compile(r"\bline (\d+):")


def numbered(text: str, marked: set[int]) -> str:
    """`L12: code`, and `L12*: code` on the lines that the errors name."""
    return "\n".join(f"L{i}{'*' if i in marked else ''}: {line}" for i, line in enumerate(text.splitlines(), 1))


def strip_numbers(text: str) -> str:
    """The model copies the line numbers now and then. Only when every line has one: else it is code."""
    lines = text.split("\n")
    filled = [line for line in lines if line.strip()]
    if filled and all(_LINE_NO.match(line) for line in filled):
        return "\n".join(_LINE_NO.sub("", line, count=1) for line in lines)
    return text


def names_in(code: str) -> set[str]:
    return {n for pair in _NAMES.findall(code) for n in pair if n and n not in _NOT_NAMES}


def build_errors(output: str, root: Path) -> dict[str, list[str]]:
    """File -> errors, from the output of ngc, tsc or ng build."""
    found: dict[str, list[str]] = {}
    base = root.as_posix().rstrip("/") + "/"
    for name, line, _, message in _ERROR.findall(_ANSI.sub("", output)):
        if message.lower().startswith("warning"):
            continue
        path = re.sub(r"^(?:\.{1,2}/)+", "", name.replace("\\", "/"))  # ngc counts from its settings file in .picocoder
        path = path[len(base):] if path.lower().startswith(base.lower()) else path
        text = f"line {line}: {one_line(message, 220)}"
        if text not in found.setdefault(path, []):
            found[path].append(text)
    return found


class Stop(Exception):
    """The build cannot go on. The message says why and what to do."""


@dataclass
class Result:
    written: list[str] = field(default_factory=list)
    left: list[str] = field(default_factory=list)  # for the user to do


FILE_SCHEMA = json_object(content=STRING)
FILE_PROMPT = (
    "You write one file of a software project. content: the complete file, ready to save. Write only what this file needs for the step. "
    "Import only from the listed packages and files, with correct relative paths, and use only names that these files have. "
    "No placeholders, no explanations, no keys or passwords. Reply in JSON."
)
ANGULAR_HINT = (
    "Angular {major}: standalone components, no NgModule. A component lists what its template uses in `imports`. "
    "Use inject(). Routes are in src/app/app.routes.ts and providers in src/app/app.config.ts."
)


class BuildRun(SkillRun):
    temperature = 0.0

    def __init__(self, app: "App", number: int | None):
        super().__init__(app)
        self.number = number
        self.root = app.config.workspace_root
        self.folder = ""  # where commands run, after a `cd`
        self.approved: set[str] = set()
        self.left: list[str] = []
        self.finished: list[int] = []

    def say(self, text: str, style: str = "dim") -> None:
        self.console.print(Text(text, style=style))

    def exists(self, path: str) -> bool:
        return (self.root / path).exists()

    def package_json(self) -> dict:
        try:
            data = json.loads((self.root / "package.json").read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def packages(self) -> dict[str, str]:
        data = self.package_json()
        return {**(data.get("dependencies") or {}), **(data.get("devDependencies") or {})}

    # -- the run ------------------------------------------------------------------------------------------------
    def run(self) -> bool:
        file = find_file(self.root, PLAN_FILE)
        if file is None:
            self.say(f"There is no {PLAN_FILE} here. Use /plan <what to build> first.", "yellow")
            return False
        text = read_text(file)[0]
        steps = parse_plan(text)
        todo = [s for s in steps if not s.done and (self.number is None or s.number == self.number)]
        if not todo:
            if steps and (self.number is None or any(s.number == self.number for s in steps)):
                self.say("Nothing left to do: marked as done in the plan.", "green")
            else:
                self.say(f"{PLAN_FILE} has no step {self.number or 'that I can read'}.", "yellow")
            return False
        self.app.use_job("code")
        self.model = self.own_model = self.app.config.model_name
        self.decisions = list(dict.fromkeys(rules_part(full_rules(self.app.config), "Decisions") + rules_part(text, "Decisions")))
        self.about = "\n".join([text.split("\n", 1)[0], full_rules(self.app.config), *self.decisions])
        section(self.console, "Build", self.model)
        asks = {"ALL": "Auto ALL: every command runs without asking.",
                "ON": "Auto ON: safe commands run alone; I ask before the others."}.get(auto_label(self.app.config), "I ask before each command.")
        self.say(f"{asks} Ctrl+C stops and keeps the finished steps; /build goes on from there.")
        if self.model != DEFAULT_MODEL:
            self.say(f"{DEFAULT_MODEL} was better at repairing its own files. Change with /model code {DEFAULT_MODEL}.", "yellow")
        self.steps = steps
        lookup, why, item = PackageLookup(), "", todo[0]
        try:
            for item in todo:
                section(self.console, f"Step {item.number} of {len(steps)}", item.step.title)
                result = self.build_step(item, lookup)
                if result is None:
                    continue
                self.left += [f"Step {item.number}: {t}" for t in result.left]
                if not result.left:
                    self.mark_done(file, item)
                    self.finished.append(item.number)
                    self.say(f"Step {item.number} is done.", "green")
                    self.offer_commit(item, result.written)
        except Stop as exc:
            why = f"Stopped at step {item.number}: {exc}"
        except KeyboardInterrupt:
            why = f"Stopped at step {item.number} by you. Files that are written stay; /undo takes them back one by one."
        except OllamaError as exc:
            self.ollama_ok = False
            why = f"Stopped at step {item.number}: {exc}"
        finally:
            lookup.close()
        self.report(why)
        return True

    def report(self, why: str) -> None:
        section(self.console, "Result")
        done = f"Finished: step {', '.join(map(str, self.finished))}." if self.finished else "No step was finished."
        self.say(done, "green" if self.finished else "yellow")
        if why:
            self.say(why, "yellow")
        if self.left:
            self.say("For you to do:\n" + "\n".join(f"- {t}" for t in self.left), "")
        if self.finished:
            self.say("A passing build shows that the code compiles, not that it works or is secure.")
        self.app.messages += [
            {"role": "user", "content": f"I ran /build for {PLAN_FILE}. {one_line(' '.join([done, why, *self.left]), 900)}"},
            {"role": "assistant", "content": "Understood."},
        ]

    @staticmethod
    def mark_done(file: Path, item: PlanStep) -> None:
        text, fmt = read_text(file)
        lines = text.split("\n")
        if item.line < len(lines) and _HEADING.match(lines[item.line].rstrip("\r")):
            lines[item.line] = lines[item.line].replace("[ ]", "[x]", 1)
            write_text(file, "\n".join(lines), fmt)

    # -- one step -------------------------------------------------------------------------------------------------
    def build_step(self, item: PlanStep, lookup: PackageLookup) -> Result | None:
        """None when there is nothing here that picocoder can do."""
        step, result = item.step, Result()
        files = [f.replace("\\", "/").removeprefix("./") for f in step.files]
        there = [f for f in files if self.exists(f)]  # from an earlier run that stopped
        step.files = [f for f in files if f not in there]
        step.changes = list(dict.fromkeys(there + [f.replace("\\", "/").removeprefix("./") for f in step.changes]))
        if files or step.changes:
            for command in [c for c in step.commands if WRITES_FILE.search(c)]:
                self.say(f"Skipped `{one_line(command, 60)}`: I write the listed files myself.")
                step.commands.remove(command)
        self.check_step(item, lookup)
        if not (step.files or step.changes or step.commands):
            self.say("\n".join(f"- {a}" for a in step.actions), "")
            self.say("No files or commands are listed, so this one is for you. It stays open.", "yellow")
            self.left.append(f"Step {item.number}: {step.title}")
            return None
        late = [c for c in step.commands if _AFTER_FILES.search(c) and not packages_in(c)]
        self.folder = ""
        for command in step.commands:
            if command not in late:
                self.command(command, bool(files))
        earlier = {f.replace("\\", "/").removeprefix("./") for s in self.steps if s.number < item.number for f in s.step.files + s.step.changes}
        kept = [f for f in there if f not in earlier]  # made by a run that stopped, and perhaps corrected by the user since
        for path in kept:
            self.say(f"Kept {path}: it is already there. I only check it.")
        result.written += kept
        for path in [*step.files, *step.changes]:
            if path not in kept:
                self.write(path, step, result)
        self.install_imports(result.written)
        if result.written or any(packages_in(c) for c in step.commands):
            self.check_build(step, result)
        for command in late:
            self.command(command)
        return result

    def check_step(self, item: PlanStep, lookup: PackageLookup) -> None:
        """Refuse a step that is dangerous or cannot work in this folder as it is now."""
        self.safety = SafetyCheck("\n".join([self.about, *self.packages()]))
        report = PlanChecker(self.root, self.decisions, lookup, about=self.about).check(item.step)
        fix = f"Change step {item.number} in {PLAN_FILE}, or write a new plan with /plan."
        if report.unsafe:
            raise Stop("it is not safe to build.\n" + "\n".join(f"- {r}" for r in report.unsafe) + f"\n{fix}")
        problems = [p for p in report.problems if "already" not in p]  # from an earlier run: skipped below
        if problems:
            raise Stop("it does not fit the project.\n" + "\n".join(f"- {p}" for p in problems) + f"\n{fix}")

    # -- commands ---------------------------------------------------------------------------------------------------
    def command(self, command: str, writes_files: bool = False) -> None:
        w = words(command)
        if not w or command.startswith("#"):
            return
        plain = " ".join(w)  # `npx @angular/cli test` reads as `ng test`
        if w[0] == "cd" and len(w) > 1:
            folder = w[1].replace("\\", "/").strip("/")
            self.folder = folder if folder != "." and ".." not in folder and (self.root / folder).is_dir() else ""
            return
        if _KEEPS_RUNNING.search(plain):
            return self.say(f"Skipped `{command}`: it runs until you stop it. Try it yourself in another terminal.")
        if _FOR_USER.search(plain):
            self.say(f"Skipped `{command}`: it asks for your input or sends something away.")
            return self.left.append(f"Run `{command}` yourself if you need it.")
        if writes_files and re.match(r"ng (?:generate|g)\b", plain):
            return self.say(f"Skipped `{command}`: I write the listed files myself.")
        if _BUILDS.match(plain) or (w[0] in {"mkdir", "md"} and len(w) == 2 and self.exists(w[1])):
            return  # the build check does the first
        if "new" in w and any("angular/cli" in a or a == "ng" for a in w[:4]) and self.exists("angular.json"):
            if self.exists("node_modules"):
                return self.say("Skipped: the Angular project exists already.")
            command = "npm install"  # an earlier run stopped before the packages were there
        elif self.installed(command):
            return self.say(f"Skipped `{command}`: already installed.")
        elif _NG_TEST.match(plain) and self.exists("angular.json"):
            command = "npx ng test --watch=false --browsers=ChromeHeadless"  # `npm test` waits for changes forever
        if w[0] in _CLOUD or re.search(r"\b(?:deploy|publish)\b", command):
            self.say("This can create or change real things in your cloud account and cost money. /undo does not take it back.", "bold yellow")
        code, _ = self.run_command(command)
        if code != 0:
            raise Stop(f"`{command}` failed with exit code {code}. The output is above.")

    def run_command(self, command: str, key: str = "", own: bool = False) -> tuple[int, str]:
        """Ask, run and show the end of the output. With `key`, one approval counts for the whole run.
        `own`: written by picocoder itself (the build check, a commit), so Auto ON runs it like a safe command."""
        if own and self.app.config.auto_safe_shell and not self.app.config.auto_approve_shell:
            self.say("Auto ON: picocoder's own command runs without asking.")
            self.app.console.print(Text(command, style="bold"))
        elif not key or key not in self.approved:
            if key:
                self.say("This checks the project after each step. I ask only once in this run.")
            if not self.app.safety.approve_shell(command):
                raise Stop(f"you refused `{one_line(command, 120)}`.")
            if key:
                self.approved.add(key)
        self.say("Running. This can take some minutes...")
        self.app.shell_ran = True
        full = f"Set-Location {quoted(self.folder)}; {command}" if self.folder and not key else command
        code, output = self.app.tools.run_shell_now(full, COMMAND_TIMEOUT)
        shown = _ANSI.sub("", output).strip()
        if shown and (code != 0 or not key):
            self.say(truncate_output(shown)[-1500:])
        return code, output

    def installed(self, command: str) -> bool:
        wanted = [p.name for p in packages_in(command) if p.registry == "npm"]
        have = self.packages()
        return words(command)[:1] == ["npm"] and bool(wanted) and all(n in have and self.exists(f"node_modules/{n}") for n in wanted)

    def install_imports(self, written: list[str]) -> None:
        """Ask to install a well-known package that a new file uses and the plan forgot. Other names could be invented, or traps."""
        have = self.packages()
        if not have:
            return
        used = {n for f in written if f.endswith((".ts", ".js", ".tsx", ".jsx")) and self.exists(f) for n in _IMPORTS.findall(read_text(self.root / f)[0])}
        self.folder = ""
        for name in sorted(used & set(REAL_PACKAGES.values()) - set(have)):
            self.say(f"The new code uses `{name}`, and the plan does not install it.")
            self.command(f"npm install {name}")
            written += [f for f in ("package.json", "package-lock.json") if self.exists(f) and f not in written]  # for the commit

    # -- files ---------------------------------------------------------------------------------------------------------
    def write(self, path: str, step: Step, result: Result) -> None:
        target = self.root / path
        if _BY_COMMAND.search(path):
            if path.endswith("angular.json"):
                result.left.append(f"change {path} as the step says. I do not change project settings.")
            return  # package.json changes with npm install
        if _ENV_FILE.search(path) and not path.endswith(".env.example"):
            return self.write_env_example(path, step, result)
        if not _TEXT_FILE.search(path):
            if "." in path.rsplit("/", 1)[-1]:
                result.left.append(f"add {path}. I only write text files.")
            return
        old = read_text(target)[0] if target.is_file() else ""
        if _START_PAGE.search(old):
            old = ""  # Angular's example page is replaced as a whole
        lines = len(old.splitlines())
        if lines > MAX_LINES:
            raise Stop(f"`{path}` has {lines} lines. I do not rewrite files over {MAX_LINES} lines, because the model loses parts of them. "
                       "Make this change yourself, then mark the step [x].")
        content = self.file_content(path, old, step)
        self.save(path, content, result)
        if _SETTINGS_FILE.search(path) and _SAMPLE_VALUE.search(content):
            self.left.append(f"Put your own values in {path}. The model wrote examples.")
        for link in _STYLE_LINK.findall(content):
            style = (Path(path).parent / link).as_posix()
            if not self.exists(style) and style not in step.files:  # the most common build error in tests
                self.save(style, f"/* Styles for {Path(path).name} */\n", result)

    def save(self, path: str, content: str, result: Result) -> None:
        output = self.app.write_file(path, content)
        failed = output.startswith("ERROR")
        self.say(output.split("\n")[0].replace(" You can edit_file it now.", ""), "red" if failed else "dim")
        if not output.startswith(("OK", "No change")):
            raise Stop(f"`{path}` could not be saved." if failed else f"you refused to save `{path}`.")
        if output.startswith("OK") and path not in result.written:
            result.written.append(path)

    def write_env_example(self, path: str, step: Step, result: Result) -> None:
        """Never a file with real values: only the names, for the user to fill in."""
        names = dict.fromkeys(re.findall(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b", "\n".join(step.actions)))
        if names and not self.exists(".env.example"):
            self.save(".env.example", "".join(f"{n}=\n" for n in names), result)
        if not self.exists(path):
            self.left.append(f"Create {path} yourself with your own values, and keep it out of Git. I do not write files with secrets.")

    def file_content(self, path: str, old: str, step: Step, errors: str = "", known: str = "") -> str:
        """The complete file from the model, asked again once when code finds something wrong with it.
        `known`: real declarations for the errors, from the installed type files."""
        prompt = self.file_prompt(path, old, step, errors, known)
        label, why = f"{'repairing' if errors else 'writing'} {path}", ""
        for self.temperature in (0.0, 0.5):  # at 0 the model repeats itself
            again = f"\n\nYour last try was not used: {why}" if why else ""
            data = self.ask_model(label, self.system(), prompt + again, FILE_SCHEMA, FILE_TOKENS) or {}
            content = re.sub(r"\A\s*```[\w-]*\n|\n```\s*\Z", "", str(data.get("content") or "")).strip("\n")
            if errors:
                content = strip_numbers(content)
            why = self.wrong_content(path, old, content, bool(errors))
            if not why:
                return content + "\n"
        raise Stop(f"the model could not write `{path}`. {why}")

    def wrong_content(self, path: str, old: str, content: str, repairing: bool) -> str:
        if not content.strip():
            return "The reply was too long or empty. Write a shorter file."
        danger = self.safety.file(path, content)
        if danger:
            return danger
        if _LEFT_OUT.search(content):
            return "It leaves code out with a placeholder comment. Write the complete file."
        if path.endswith(".ts") and "@angular/core" in self.packages():
            if _NO_ENV.search(content):
                return "An Angular app has no process.env and no import.meta.env. Write each value as text, such as 'YOUR_USER_POOL_ID'."
            if _OLD_AMPLIFY.search(content):
                return "aws-amplify has no Auth and no Storage. Import the functions from 'aws-amplify/auth' and 'aws-amplify/storage'."
        if path.endswith(".json"):
            try:
                json.loads(content)
            except ValueError:
                return "It is not valid JSON."
        if repairing and any(_LINE_NO.match(line) for line in content.splitlines()):
            return "Some lines still start with L and a number. Do not copy the line numbers into the file."
        if repairing and content.strip() == old.strip():
            return "It is the same file, so the same errors are in it. Change or remove the lines that the errors name."
        lost = [] if repairing else sorted(names_in(old) - names_in(content))
        return f"It lost {', '.join(lost[:5])} from the file. Keep everything that the step does not change." if lost else ""

    def system(self) -> str:
        major = re.search(r"\d+", str(self.packages().get("@angular/core", "")))
        return FILE_PROMPT + (f" {ANGULAR_HINT.format(major=major[0])}" if major else "")

    def file_prompt(self, path: str, old: str, step: Step, errors: str, real: str = "") -> str:
        packages = ", ".join(n for n in self.packages() if not n.startswith(("@types/", "karma", "jasmine")))
        parts = [
            "Decisions:\n" + "\n".join(self.decisions)[:700] if self.decisions else "",
            f"The step: {step.title}\n" + "\n".join(f"- {a}" for a in step.actions)[:1500],
            f"Installed packages: {one_line(packages, 500)}." if packages else "",
        ]
        known = facts(self.about)
        if errors:
            marked = {int(n) for n in _ERROR_LINE.findall(errors)}
            task = (f"The file {path} now, with line numbers (L12*: marks a line with an error):\n{numbered(old, marked)}\n\n"
                    f"The build fails in this file:\n{errors}\n\n"
                    f"Write the complete corrected file {path}, without the line numbers.")
        elif old:
            task = (f"The file {path} now:\n{old}\n\nWrite the complete file {path} with the changes of this step that belong in it. "
                    "Keep everything else.")
        else:
            task = f"Write the new file {path}."
        # the real declarations come before related files: when room is short, those are left out first
        room = int((self.app.config.num_ctx - FILE_TOKENS - 400) * CHARS_PER_TOKEN) - sum(map(len, parts)) - len(known) - len(real) - len(task)
        return "\n\n".join(p for p in [*parts, self.related(path, old, step, room), known, real, task] if p)

    def related(self, path: str, old: str, step: Step, room: int) -> str:
        """The names of the project's files, and the text of those this file most likely uses."""
        files = [p.relative_to(self.root).as_posix() for p in iter_files(self.root, OUTLINE_EXTENSIONS - {".md"})]
        files = [f for f in files if f != path and not f.endswith(".spec.ts") and ("/" in f or f.endswith(".py"))]
        if not files or room < 300:
            return ""
        texts = ["Files in the project: " + one_line(", ".join(files), min(700, room // 3)) + "."]
        room -= len(texts[0])
        said = "\n".join(step.actions) + old
        own = Path(path).name.rsplit(".", 1)[0]

        def score(name: str) -> int:
            base = Path(name).name.rsplit(".", 1)[0]
            return 4 * (name in step.files + step.changes) + 3 * (base == own) + 2 * (Path(name).name in said or f"/{base}'" in old)

        for name in sorted((f for f in files if score(f)), key=score, reverse=True)[:5]:
            text = read_text(self.root / name)[0].strip()
            if len(text) < min(2000, room - 100) and not _START_PAGE.search(text):
                texts.append(f"{name}:\n{text}")
                room -= len(texts[-1]) + 2
        return "\n\n".join(texts)

    # -- the build check ------------------------------------------------------------------------------------------------
    def build_command(self, result: Result) -> str:
        if self.exists("angular.json") and self.exists("node_modules/@angular/compiler-cli"):
            # `ng build` skips files that the app does not use yet, so ngc checks all of them first
            self.app.undo.ensure_dirs()
            tests = any(f.endswith(".spec.ts") for f in result.written)
            more = [f"../{f}" for f in result.written if f.endswith(".spec.ts") or (f.endswith(".ts") and not f.startswith("src/"))]
            (self.root / ".picocoder" / "tsconfig.check.json").write_text(json.dumps({
                "extends": "../tsconfig.json",
                "compilerOptions": {"noEmit": True, "types": ["jasmine"] if tests else []},
                "files": ["../src/main.ts", *more], "include": ["../src/**/*.ts"], "exclude": ["../src/**/*.spec.ts"],
            }, indent=2), encoding="utf-8")
            return "npx ngc -p .picocoder/tsconfig.check.json; if ($LASTEXITCODE -ne 0) { exit 1 }; npm run build"
        if "build" in (self.package_json().get("scripts") or {}):
            return "npm run build"
        python = [quoted(f) for f in result.written if f.endswith(".py")]
        return f"python -m py_compile {' '.join(python)}" if python else ""

    def check_build(self, step: Step, result: Result) -> None:
        """Build, and let the model repair its files from the errors while that helps."""
        command = self.build_command(result)
        if not command:
            return self.say("Not checked: this project has no build command.", "yellow")
        before, seen, better, falling = None, {}, {}, True
        counts: list[int] = []
        self.found: dict[str, list[Fact]] = {}
        for attempt in range(MAX_REPAIRS + EXTRA_REPAIRS + 1):
            code, output = self.run_command(command, key=BUILD_KEY, own=True)
            if code == 0:
                (self.app.undo.state_dir / STOP_FILE).unlink(missing_ok=True)  # an old hand-off is out of date now
                return self.say("The project builds.", "green")
            errors = build_errors(output, self.root)
            mine = [p for p in errors if p in result.written and self.exists(p)]
            count = sum(map(len, errors.values()))
            if not mine:
                raise Stop("the project does not build, and the errors are not in files that I wrote in this step. The output is above.")
            counts.append(count)
            falling = falling and (before is None or count < before)
            limit = MAX_REPAIRS + EXTRA_REPAIRS * falling
            if attempt >= limit or (before is not None and (count > before or errors == seen)):
                taken_back = before is not None and count > before
                if taken_back:
                    for path, old in better.items():
                        write_text(self.root / path, old, read_text(self.root / path)[1])
                    self.say("The repair made it worse, so I put the version before it back.", "yellow")
                    count, errors = before, seen
                    mine = [p for p in errors if p in result.written and self.exists(p)]
                where = self.hand_off(step, command, counts, errors, mine, taken_back)
                raise Stop(f"the project does not build, and the model could not repair it (errors left: {count}). "
                           f"Fix {', '.join(mine[:MAX_BROKEN_FILES])}, then use /build again. Details: {where}")
            before, seen, better = count, errors, {}
            self.say(f"Build errors: {count}. The model tries to repair them.", "yellow")
            for path in mine[:MAX_BROKEN_FILES]:
                old = better[path] = read_text(self.root / path)[0]
                found = library_facts(self.root, path, old, errors[path][:8])
                self.found.update(found)
                real = TypeFacts.render(found)
                if real:
                    self.say(f"Gave the model the real declarations of {', '.join(dict.fromkeys(f.name for fs in found.values() for f in fs))}.")
                try:
                    new = self.file_content(path, old, step, "\n".join(f"- {e}" for e in errors[path][:8]), real)
                except Stop as exc:
                    where = self.hand_off(step, command, counts, errors, mine, False)
                    raise Stop(f"the project does not build. {str(exc)[:1].upper()}{str(exc)[1:]} Fix {path}, then use /build again. "
                               f"Details: {where}") from None
                self.save(path, new, result)

    def hand_off(self, step: Step, command: str, counts: list[int], errors: dict[str, list[str]], mine: list[str], taken_back: bool) -> str:
        """What is left, for the user or another agent: each error with its line of code and the real declaration found."""
        lines = [f"# /build stopped: {step.title}", "",
                 f"Build command: `{command}`",
                 f"Errors per try: {' -> '.join(map(str, counts))}" + (" (the last repair made it worse and was taken back)" if taken_back else ""),
                 "", "## Errors left", ""]
        shown: list[str] = []
        for path in mine:
            whole = read_text(self.root / path)[0]
            text = whole.splitlines()
            new = [e for e in errors.get(path, [])[:8] if e not in self.found]  # errors from the last try had no lookup yet
            if new:
                self.found.update(library_facts(self.root, path, whole, new))
            for error in errors.get(path, [])[:8]:
                code, real = [], []
                m = _ERROR_LINE.search(error)
                if m and 0 < int(m[1]) <= len(text):
                    n = int(m[1])
                    code = [f"L{i}{'*' if i == n else ''}: {text[i - 1]}" for i in range(max(1, n - 1), min(len(text), n + 1) + 1)]
                for fact in self.found.get(error, []):
                    real += [f"Real declaration ({fact.where}):", fact.text]
                lines += [f"### {path}, {error}", *(["```", *code, "```"] if code else []),
                          *(x for i in range(0, len(real), 2) for x in (real[i], "```ts", real[i + 1], "```")), ""]
                shown.append(one_line(f"{path}, {error}", 300) + "".join(f"\n  {c}" for c in code) + "".join(f"\n  {r}" for r in real)[:500])
        lines += ["## Next", "", "Fix the files named above, then run `/build` again. It keeps your files and only checks them."]
        file = self.app.undo.state_dir / STOP_FILE
        where = file.relative_to(self.root).as_posix()
        try:
            self.app.undo.ensure_dirs()
            file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            where = "the errors above (the file could not be written)"
        if shown:
            more = f"\n(and {len(shown) - SHOWN_ERRORS} more in {where})" if len(shown) > SHOWN_ERRORS else ""
            self.say("Errors left:\n" + "\n".join(shown[:SHOWN_ERRORS]) + more, "")
        return where

    # -- git --------------------------------------------------------------------------------------------------------------
    def offer_commit(self, item: PlanStep, written: list[str]) -> None:
        """One local commit per finished step, as a way back from commands too. Refusing it is fine."""
        installs = any(packages_in(c) for c in item.step.commands)
        files = [*written, *(f for f in ("package.json", "package-lock.json") if installs and written and self.exists(f) and f not in written)]
        if not files or not self.exists(".git"):
            return
        names, self.folder = " ".join(quoted(f) for f in files), ""
        title = quoted(f"Step {item.number}: {item.step.title}".replace('"', ""))
        try:
            code, _ = self.run_command(f"git add -- {names}; git commit -m {title} -- {names}", own=True)
        except Stop:
            return self.say("Not committed.")
        if code != 0:
            self.say("The commit did not work. The build goes on.", "yellow")


def run(app: "App", text: str) -> bool:
    m = re.search(r"\bstep\s+(\d+)\b", text, re.IGNORECASE) or re.match(r"^\s*(\d+)\s*$", text)
    return BuildRun(app, int(m[1]) if m else None).run()
