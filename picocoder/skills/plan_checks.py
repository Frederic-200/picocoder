"""Checks for a written plan step, done by code because a small model does not notice its own inventions.

A problem is something code is sure about: the model gets one chance to rewrite the step. A note is
something code cannot judge. Commands from a plan are only read here, never run.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable
from urllib.parse import quote

import httpx

from picocoder.cancel import cancellable
from picocoder.command_check import SUBCOMMANDS, AwsCommands, aws_problems, closest, words  # noqa: F401 (also imported from here)

from picocoder.skills.safety_checks import SafetyCheck

if TYPE_CHECKING:
    from picocoder.skills.plan import Step

# -- reading commands ----------------------------------------------------------------------------------

NG_SCHEMATICS = frozenset(
    "ai-config app app-shell application c cl class component config d directive e enum environments g guard i interceptor "
    "interface lib library m module p pipe r resolver s service service-worker tailwind web-worker".split()
)
NOT_WINDOWS = frozenset("apt apt-get brew chmod chown export open source sudo touch yum".split())
# Commands that Windows PowerShell always has, and ones that are checked elsewhere.
SHELL_WORDS = frozenset(
    "cat cd chdir cls cmd copy cp curl del dir echo erase explorer foreach if ls md mkdir move mv node npx pnpm powershell "
    "pwd pwsh py python rd ren rm rmdir set setx sleep start tar type where winget yarn".split()
)
QUOTED_TOOLS = frozenset(SUBCOMMANDS) | NOT_WINDOWS | {"aws", "cd", "npx", "pip3", "pnpm", "python", "yarn"}
USUAL_SCRIPTS = frozenset("build dev e2e format lint ng preview prod serve start test watch".split())

_INLINE = re.compile(r"`([^`\n]+)`")
_CMDLET = re.compile(r"^[a-z]+-[a-z]+$")
# `echo code > file` also saves UTF-16 in Windows PowerShell 5.1, which many tools cannot read.
WRITES_FILE = re.compile(r"\b(?:set|add)-content\b|\bout-file\b|^(?:echo|write-output|write-host|cat|type|printf)\b.*>|<<|\bsed\s+-i\b", re.IGNORECASE)
_BROKEN = re.compile(r"^[a-z]+-(?![\w-])", re.IGNORECASE)  # such as "New-: 1. Create"
_BAD_CD = re.compile(r"^(?:cd|chdir)\s+[\"']?(?![A-Za-z]:[\\/])\S*:")


def tidy_command(command: str) -> list[str]:
    """Without a prompt sign, and cut at `&&`, which Windows PowerShell 5.1 rejects."""
    command = re.sub(r"^(?:\$|PS>|>)\s+", "", command.strip().strip("`").strip())
    parts, start, inside = [], 0, ""
    for i, ch in enumerate(command):
        if inside:
            inside = "" if ch == inside else inside
        elif ch in "\"'":
            inside = ch
        elif command.startswith("&&", i):
            parts.append(command[start:i])
            start = i + 2
    return [p.strip() for p in [*parts, command[start:]] if p.strip()]


def commands_of(step: "Step") -> list[str]:
    """The commands of a step, and those its sentences quote, such as `npm run x`."""
    quoted = []
    for text in [*step.actions, step.check]:
        for span in _INLINE.findall(text):
            if " " in span.strip() and (words(span) or [""])[0] in QUOTED_TOOLS:
                quoted += tidy_command(span)
    return list(dict.fromkeys([*step.commands, *quoted]))


# -- packages --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Package:
    registry: str  # "npm" or "PyPI"
    name: str
    version: str = ""  # only an exact one
    from_npx: bool = False


_NPM_NAME = re.compile(r"^(?:@[a-z0-9~][\w.~-]*/)?[a-z0-9~][\w.~-]*$", re.IGNORECASE)
_PIP_NAME = re.compile(r"^([A-Za-z0-9](?:[\w.-]*[A-Za-z0-9])?)(?:\[[\w,.-]*\])?((?:[=<>~!;@\s].*)?)$")
_EXACT = re.compile(r"^\d+\.\d+\.\d+(?:-[\w.]+)?$")
_OWN_REGISTRY = re.compile(r"\s(?:--registry|--index-url|--extra-index-url|--find-links|-i|-f)(?:[=\s]|$)")
_VALUE_OPTIONS = frozenset(
    "--prefix --workspace -w --tag --omit --include -r --requirement -e --editable -c --constraint -t --target".split()
)


def _npm_package(text: str, from_npx: bool = False) -> Package | None:
    scope = "@" if text.startswith("@") else ""
    name, _, version = text[len(scope):].partition("@")
    if not _NPM_NAME.match(scope + name):  # a folder, an address or an alias
        return None
    return Package("npm", scope + name, version if _EXACT.match(version) else "", from_npx)


def _starter(text: str) -> str:
    """`npm create vite@latest` runs the package create-vite."""
    if not text.startswith("@"):
        return "create-" + text
    scope, slash, name = text.partition("/")
    if slash:
        return f"{scope}/create-{name}"
    scope, at, version = text[1:].partition("@")
    return f"@{scope}/create{at}{version}"


def packages_in(command: str) -> list[Package]:
    """The packages that `command` would download from npm or PyPI."""
    w = words(command)
    if len(w) < 2 or _OWN_REGISTRY.search(command):
        return []
    args, skip = [], False
    for word in w[2:]:
        if skip:
            skip = False
        elif word.startswith("-"):
            skip = word in _VALUE_OPTIONS
        else:
            args.append(word)
    found: list[Package | None] = []
    tool, sub = w[0], w[1]
    if tool in {"npm", "pnpm", "yarn"} and sub in {"install", "i", "add"}:
        found = [_npm_package(a) for a in args]
    elif tool == "npm" and sub in {"create", "init", "innit"} and args:
        found = [_npm_package(_starter(args[0]))]
    elif tool == "npx" and not any(a in {"-p", "-c"} or a.startswith("--package") for a in w[1:]):
        found = [_npm_package(a, from_npx=True) for a in w[1:] if not a.startswith("-")][:1]
    elif (tool, sub) == ("ng", "add") and args:
        found = [_npm_package(args[0])]
    elif (tool, sub) in {("pip", "install"), ("pipx", "install"), ("poetry", "add"), ("uv", "add")}:
        for a in args:
            m = _PIP_NAME.match(a)
            if m and not re.search(r"[\\/:]|\.(?:whl|txt|zip|gz)$", a):
                exact = re.fullmatch(r"==(\d+(?:\.\d+)+)", m.group(2))
                found.append(Package("PyPI", m.group(1), exact.group(1) if exact else ""))
    return list(dict.fromkeys(p for p in found if p))


# For services whose package the model invents again and again, such as "aws-cognito-sdk".
REAL_PACKAGES = {"cognito": "aws-amplify", "amplify": "aws-amplify", "s3": "@aws-sdk/client-s3", "dynamo": "@aws-sdk/client-dynamodb"}


class PackageLookup:
    """Asks npm and PyPI whether a package exists. Only its name, and an exact version, is sent."""

    def __init__(self, client: httpx.Client | None = None):
        self.client = client
        self.offline = False
        self.known: dict[tuple[str, str, str], bool | None] = {}

    @staticmethod
    def _client() -> httpx.Client:
        return httpx.Client(timeout=5.0, follow_redirects=True)

    def exists(self, registry: str, name: str, version: str = "") -> bool | None:
        """None when it could not be checked."""
        key = (registry, name.lower(), version)
        if key not in self.known:
            self.known[key] = None if self.offline else self._ask(registry, name, version)
        return self.known[key]

    def reset(self) -> None:
        self.close()
        self.client = None

    @cancellable
    def _ask(self, registry: str, name: str, version: str) -> bool | None:
        if registry == "npm":
            url = f"https://registry.npmjs.org/{quote(name, safe='@')}" + f"/{quote(version or 'latest')}"  # a name without any version cannot be installed
        elif version:
            url = f"https://pypi.org/pypi/{quote(name)}/{quote(version)}/json"
        else:
            url = f"https://pypi.org/simple/{quote(name)}/"
        try:
            if self.client is None:
                self.client = self._client()
            status = self.client.head(url).status_code
        except (httpx.HTTPError, httpx.InvalidURL):
            self.offline = True  # one failure is enough, so a plan never waits for every name
            return None
        return {200: True, 404: False}.get(status)

    def close(self) -> None:
        if self.client is not None:
            self.client.close()


def _package_json(root: Path) -> dict | None:
    try:
        data = json.loads((root / "package.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def listed_packages(root: Path) -> set[str]:
    """Packages the project already names. They are not looked up: some may be private."""
    names: set[str] = set()
    for part in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
        group = (_package_json(root) or {}).get(part)
        names.update(str(n).lower() for n in (group if isinstance(group, dict) else {}))
    for file, pattern in (("requirements.txt", r"(?m)^\s*([A-Za-z0-9][\w.-]*)"), ("pyproject.toml", r"[\"']([A-Za-z0-9][\w.-]*)")):
        try:
            names.update(n.lower() for n in re.findall(pattern, (root / file).read_text(encoding="utf-8-sig", errors="replace")))
        except OSError:
            pass
    return names


# -- decisions -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Rival:
    name: str
    sure: str  # this wording always means it
    loose: str = ""  # enough in a decision about the same subject


# One entry per subject: the words that name the subject, then technologies that replace each other.
RIVALS: tuple[tuple[str, tuple[Rival, ...]], ...] = (
    (r"(?i)log ?in|auth|sign[ -]?(?:in|up)|account", (
        Rival("Cognito", r"(?i)\bcognito\b"),
        Rival("Firebase Authentication", r"(?i)\bfirebase auth\w*|\bfirebase/auth\b", r"(?i)\bfirebase\b"),
        Rival("Auth0", r"(?i)\bauth0\b"),
        Rival("Supabase Auth", r"(?i)\bsupabase auth\w*", r"(?i)\bsupabase\b"),
        Rival("Clerk", r"\bClerk\b|@clerk/"),
        Rival("Keycloak", r"(?i)\bkeycloak\b"),
        Rival("Okta", r"(?i)\bokta\b"),
    )),
    (r"(?i)database|\bdb\b|\bdata\b|records", (
        Rival("MySQL", r"(?i)\bmysql2?\b"),
        Rival("MariaDB", r"(?i)\bmariadb\b"),
        Rival("PostgreSQL", r"(?i)\bpostgres(?:ql)?\b"),
        Rival("MongoDB", r"(?i)\bmongo(?:db|ose)\b"),
        Rival("DynamoDB", r"(?i)\bdynamodb\b"),
        Rival("Firestore", r"(?i)\bfirestore\b"),
        Rival("SQLite", r"(?i)\bsqlite3?\b"),
        Rival("SQL Server", r"(?i)\bsql server\b|\bmssql\b"),
    )),
    (r"(?i)stor(?:e|ed|age)|upload|image|photo|file", (
        Rival("Amazon S3", r"(?i)\bs3\b"),
        Rival("Firebase Storage", r"(?i)\bfirebase storage\b|\bfirebase/storage\b", r"(?i)\bfirebase\b"),
        Rival("Cloudinary", r"(?i)\bcloudinary\b"),
        Rival("Azure Blob Storage", r"(?i)\bazure blob\b|@azure/storage-blob"),
        Rival("Google Cloud Storage", r"(?i)\bgoogle cloud storage\b|@google-cloud/storage"),
        Rival("Supabase Storage", r"(?i)\bsupabase storage\b", r"(?i)\bsupabase\b"),
    )),
    (r"(?i)host|deploy|publish", (
        Rival("Amplify Hosting", r"(?i)\bamplify (?:hosting|publish|add hosting)\b", r"(?i)\bamplify\b"),
        Rival("Vercel", r"(?i)\bvercel\b"),
        Rival("Netlify", r"(?i)\bnetlify\b"),
        Rival("Firebase Hosting", r"(?i)\bfirebase (?:hosting|deploy)\b", r"(?i)\bfirebase\b"),
        Rival("GitHub Pages", r"(?i)\bgithub pages\b|\bgh-pages\b"),
        Rival("Cloudflare Pages", r"(?i)\bcloudflare pages\b"),
        Rival("Heroku", r"(?i)\bheroku\b"),
    )),
    (r"(?i)framework|front ?end|\bui\b|\bbuilt\b", (
        Rival("Angular", r"\bAngular\b|@angular/|\bng (?:new|generate|serve|build|add)\b", r"(?i)\bangular\b"),
        Rival("React", r"\bReact\b(?! to\b)|\breact-[a-z]|\buse(?:Effect|State|Context)\b|\.[jt]sx\b|\bNext\.js\b|\bcreate-next-app\b",
              r"(?i)\breact\b|\bnext\.?js\b"),
        Rival("Vue", r"\bVue\b|\.vue\b|\bNuxt\b", r"(?i)\bvue\b|\bnuxt\b"),
        Rival("Svelte", r"\bSvelte(?:Kit)?\b|\.svelte\b", r"(?i)\bsvelte"),
    )),
    (r"(?i)package manager", (
        Rival("npm", r"(?m)^npm (?:i|install|run|ci|init|create)\b", r"(?i)\bnpm\b"),
        Rival("yarn", r"(?m)^yarn\b|`yarn\b", r"(?i)\byarn\b"),
        Rival("pnpm", r"(?m)^pnpm\b|`pnpm\b", r"(?i)\bpnpm\b"),
    )),
)
_NEGATED = re.compile(
    r"\b(?:not?|never|avoid|without|instead of|rather than|replac\w+|remov\w+|exclud\w+|migrat\w+ from|unlike|don'?t)\b[^.;,\n]{0,40}$",
    re.IGNORECASE,
)
_EXCLUDES = re.compile(r"\b(?:exclud\w+|left out|leave out|not included|out of scope|avoid)\b", re.IGNORECASE)


def _uses(pattern: str, text: str) -> tuple[bool, bool]:
    """(used, ruled out) for the places where `pattern` occurs in `text`."""
    used = ruled_out = False
    for m in re.finditer(pattern, text) if pattern else ():
        if _NEGATED.search(text[max(0, m.start() - 80):m.start()]):
            ruled_out = True
        else:
            used = True
    return used, ruled_out


def decision_conflicts(decisions: Iterable[str], text: str) -> list[str]:
    """Where `text` uses a technology that a decision replaced or ruled out."""
    out = []
    decisions = [d.lstrip("- ").strip() for d in decisions]
    for subject, rivals in RIVALS:
        chosen: dict[str, str] = {}
        banned: dict[str, str] = {}
        for line in decisions:
            for rival in rivals:
                used, ruled_out = _uses(rival.sure, line)
                if not (used or ruled_out) and re.search(subject, line):
                    used, ruled_out = _uses(rival.loose, line)
                if ruled_out or (used and _EXCLUDES.search(line)):
                    banned[rival.name] = line
                elif used:
                    chosen[rival.name] = line
        for rival in rivals:
            against = banned.get(rival.name) or next(iter(chosen.values()), "")
            if against and rival.name not in chosen and _uses(rival.sure, text)[0]:
                out.append(f'It uses {rival.name}, but the decision is "{against}".')
    return out


# -- files and the whole step ------------------------------------------------------------------------------

_ANGULAR_FILES = re.compile(
    r"(?:angular\.json|package(?:-lock)?\.json|tsconfig[\w.]*\.json|readme\.md|\.gitignore|\.editorconfig|public/favicon\.ico|"
    r"src/(?:main(?:\.server)?\.ts|server\.ts|index\.html|styles\.\w+)|src/app/app(?!\.module)(?:\.[\w-]+)*\.(?:ts|html|css|scss|sass|less))"
)
_USES_FILE = re.compile(r"(?:read|open|inspect|check|review|update|modify|edit|verify|change|extend)\b", re.IGNORECASE)
_NAMED_FILE = re.compile(
    r"(?<![\w/@.:-])((?:\.{0,1}[\w-][\w.-]*/)+[\w.-]*\w\.(?:ts|js|mjs|json|html|css|scss|py|ya?ml|md)"
    r"|package\.json|angular\.json|tsconfig\.json|\.gitignore|\.env(?:\.\w+)?|requirements\.txt)(?![\w/-])"
)
_NOT_A_PATH = re.compile(r'[<>"|?*\x00-\x1f]|://')


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)
    wrong: list[str] = field(default_factory=list)  # the commands and paths that the problems are about
    notes: list[str] = field(default_factory=list)
    unsafe: list[str] = field(default_factory=list)  # these are problems too

    def lines(self) -> list[str]:
        return [p for p in self.problems if p not in self.unsafe] + [f"Not checked: {n}" for n in self.notes]

    def weight(self) -> tuple[int, int]:
        """To compare two versions of a step: the lower one is better."""
        return len(self.unsafe), len(self.problems)


@dataclass
class Effects:
    """What commands leave behind in the project."""

    files: set[str] = field(default_factory=set)
    names: set[str] = field(default_factory=set)  # given to a generator, as in `ng generate component login`
    folders: set[str] = field(default_factory=set)  # project folders, left out when paths are compared
    packages: set[str] = field(default_factory=set)
    angular: bool = False
    generated: bool = False  # a project generator ran, so files may exist that no step names

    def add(self, commands: Iterable[str]) -> "Effects":
        """These effects together with those of `commands`."""
        new = Effects(set(self.files), set(self.names), set(self.folders), set(self.packages), self.angular, self.generated)
        started, folder = False, ""
        for command in commands:
            started = new._one(command, started, folder)
            w = words(command)
            if w[:1] == ["cd"] and len(w) > 1:
                folder = "" if started or w[1].startswith((".", "/")) else w[1].replace("\\", "/").strip("/").lower() + "/"
        return new

    def _one(self, command: str, started: bool, inside: str) -> bool:
        w = words(command)
        args = [a for a in w[2:] if not a.startswith("-")]
        tool, sub = (w + ["", ""])[:2]
        folder = ""
        self.packages |= {p.name.lower() for p in packages_in(command)}
        if tool == "npm" and sub in {"init", "innit", "create", "install", "i", "add"}:
            self.files |= {"package.json", "package-lock.json", f"{inside}package.json", f"{inside}package-lock.json"}
        if (tool == "ng" and sub in {"new", "n"}) or (tool == "npm" and sub in {"create", "init"} and args) or (
            tool == "npx" and any(a == "new" or "create-" in a for a in w)
        ):
            started = self.generated = True
            self.angular |= tool == "ng" or "angular" in command.lower()
            self.files |= {"package.json", "package-lock.json"}
            named = args[1:] if tool == "npm" else args[:1] if tool == "ng" else []
            folder = named[0] if named else ""
        elif tool == "ng" and sub in {"generate", "g"} and args:
            self.names |= {args[1].lower().rsplit("/", 1)[-1]} if len(args) > 1 else {args[0].lower().rstrip("s")}
        elif tool == "amplify" and sub in {"init", "add"}:
            self.names.add("amplify")
        elif (tool, sub) in {("git", "clone"), ("dotnet", "new")}:
            self.generated = True
        elif tool == "cd" and started:
            folder = sub
        folder = folder.strip("./\\").lower()
        if folder and not re.search(r"[\\/]", folder):
            self.folders.add(folder)
        return started


class PlanChecker:
    """Checks steps in order and remembers what the accepted ones create and install."""

    def __init__(self, root: Path, decisions: Iterable[str], lookup: PackageLookup, aws: AwsCommands | None = None, about: str = ""):
        self.root, self.decisions, self.lookup = root, list(decisions), lookup
        self.safety = SafetyCheck("\n".join([about, *self.decisions, *listed_packages(root)]))
        self.aws = aws or AwsCommands()
        self.listed = listed_packages(root)
        package = _package_json(root)
        scripts = (package or {}).get("scripts")
        self.scripts = USUAL_SCRIPTS if package is None else frozenset(scripts if isinstance(scripts, dict) else ())
        self.before = Effects()  # of the accepted steps
        self.text = ""  # what the accepted steps say

    def key(self, path: str, effects: Effects | None = None) -> str:
        path = re.sub(r"^(?:\./)+", "", path.replace("\\", "/").strip().lower()).rstrip("/")
        first, slash, rest = path.partition("/")
        return rest if slash and first in (effects or self.before).folders else path

    def on_disk(self, path: str) -> bool:
        try:
            return (self.root / path).exists()
        except (OSError, ValueError):
            return False

    def sort_files(self, step: "Step") -> None:
        """A file that an earlier step made is changed here, and one that this step says it creates is new."""
        again = [f for f in step.files if self.key(f) in self.before.files]
        made_here = [f for f in step.changes if not self.on_disk(f) and self.key(f) not in self.before.files
                     and any(a.lower().startswith(("create ", "add ", "write ")) and f in a for a in step.actions)]
        step.files = list(dict.fromkeys([f for f in step.files if f not in again] + made_here))
        step.changes = list(dict.fromkeys(again + [f for f in step.changes if f not in step.files]))

    def check(self, step: "Step") -> Report:
        """What is wrong with `step`. Nothing is remembered until learn()."""
        report = Report()
        # watch_out is left out: it may name a technology only to warn about it
        text = "\n".join([step.title, *step.actions, *step.commands, step.check, *step.files, *step.changes])
        commands = commands_of(step)
        after = self.before.add(commands)
        for i, command in enumerate(commands):
            so_far, count = self.before.add(commands[:i]), len(report.problems)
            self._command(command, text, so_far, report)
            self._second_project(command, commands[:i], so_far, report)
            for package in packages_in(command):
                self._package(package, report)
            if len(report.problems) > count:
                report.wrong.append(command)
        self._files(step, after, commands, report)
        self._named_files(step, after, report)
        report.problems += decision_conflicts(self.decisions, text)
        for reason, part in self.safety.step(step):
            report.unsafe.append(reason)
            report.wrong.append(part)
        report.unsafe = list(dict.fromkeys(report.unsafe))
        report.problems += report.unsafe
        report.problems = list(dict.fromkeys(report.problems))
        report.notes = list(dict.fromkeys(report.notes))
        return report

    def learn(self, step: "Step") -> None:
        """Remember an accepted step, for the checks of the next ones."""
        self.before = self.before.add(commands_of(step))
        self.before.files |= {self.key(f) for f in step.files if not self._path_problem(f)}
        self.text += "\n" + "\n".join([step.title, *step.actions])

    def _command(self, command: str, text: str, so_far: Effects, report: Report) -> None:
        w = words(command)
        if w and re.match(r"\S+\.sh$", w[0]):
            report.problems.append(f"`{w[0]}` is a Linux script. Windows PowerShell does not run it.")
        if not w or not re.match(r"[a-z]", w[0]):  # a comment, a variable or a script path
            return
        tool, sub, short = w[0], w[1] if len(w) > 1 else "", command[:70]
        if command.rstrip().endswith("..."):
            report.problems.append(f"`{short}` is cut off. Use a shorter command, or put the settings in a file.")
        if WRITES_FILE.search(command):
            report.problems.append(f"`{short}` writes a file with a command. Describe the change in actions instead.")
        if re.search(r"\s<\s", re.sub(r"\"[^\"]*\"|'[^']*'", "", command)):
            report.problems.append(f"`{short}`: Windows PowerShell does not support `<`.")
        if _BROKEN.match(command):
            report.problems.append(f"`{short}` is not a command.")
        elif _BAD_CD.match(command):
            report.problems.append(f"`{short}` is not a valid folder path.")
        elif tool in NOT_WINDOWS:
            report.problems.append(f"`{tool}` is not a Windows PowerShell command (`{short}`).")
        elif tool == "aws":
            self._aws(w, report)
        elif tool in SUBCOMMANDS:
            if re.match(r"[a-zA-Z]", sub) and sub.lower() not in SUBCOMMANDS[tool] and not shutil.which(f"{tool}-{sub}"):
                hint = closest(sub.lower(), SUBCOMMANDS[tool], tool)
                report.problems.append(f"`{tool} {sub}` does not exist (`{short}`).{hint}")
            elif tool == "ng" and sub in {"generate", "g"} and len(w) > 2 and re.fullmatch(r"[a-z][a-z-]*", w[2]):
                if w[2] not in NG_SCHEMATICS:
                    report.problems.append(f"`ng generate {w[2]}` does not exist.{closest(w[2], NG_SCHEMATICS, 'ng generate')}")
            elif tool == "npm" and sub in {"run", "run-script"} and len(w) > 2 and not self._has_script(w[2], text):
                report.problems.append(f"`npm run {w[2]}`: package.json has no script `{w[2]}`, and no step adds it.")
        elif not (tool in SHELL_WORDS or _CMDLET.match(tool) or re.search(r"[\\/=:]", tool) or shutil.which(tool)
                  or any(tool in name for name in so_far.packages | self.listed)):
            report.notes.append(f"`{tool}` is not installed here, and no step installs it.")

    def _aws(self, w: list[str], report: Report) -> None:
        if len(w) < 2:
            return
        if not self.aws.below("aws"):
            if re.match(r"[a-z]", w[1]):
                report.notes.append(f"`aws {w[1]}`, because the AWS CLI is not installed here.")
            return
        report.problems += aws_problems(self.aws, w)

    def _has_script(self, name: str, text: str) -> bool:
        said = re.sub(rf"npm run(?:-script)? {re.escape(name)}(?![\w:-])", "", f"{self.text}\n{text}")
        n = rf"(?<![\w:-]){re.escape(name)}(?![\w:-])"
        return name in self.scripts or bool(re.search(rf"(?i){n}[\"'`]? script|script\w*[^.\n]{{0,60}}{n}", said))

    def _second_project(self, command: str, earlier: list[str], so_far: Effects, report: Report) -> None:
        w = words(command)
        if w[:2] == ["npm", "init"] and all(a.startswith("-") for a in w[2:]):
            elsewhere = any(words(c)[:1] in (["cd"], ["mkdir"]) for c in earlier)  # such as a folder for Lambda functions
            if not elsewhere and ("package.json" in so_far.files or self.on_disk("package.json")):
                report.problems.append(f"`{command}`: the project already has a package.json. Do not create it again.")
        elif w[:2] in (["ng", "new"], ["ng", "n"]) and (so_far.angular or self.on_disk("angular.json")):
            report.problems.append(f"`{command}`: the Angular project already exists. Do not create it again.")

    def _package(self, package: Package, report: Report) -> None:
        registry, name = package.registry, package.name
        if name.lower() in self.listed:
            return
        found = self.lookup.exists(registry, name)
        if found is None:
            report.notes.append(f"{registry} package `{name}`, because {registry} gave no answer.")
        elif not found and package.from_npx:
            report.notes.append(f"`npx {name}`: no npm package has this name, but another package may provide it.")
        elif not found:
            real = next((p for word, p in REAL_PACKAGES.items() if registry == "npm" and word in name.lower()), "")
            report.problems.append(f"The {registry} package `{name}` does not exist." + (f" Use `{real}`." if real else ""))
        elif package.version and self.lookup.exists(registry, name, package.version) is False:
            report.problems.append(f"The {registry} package `{name}` has no version {package.version}. Leave the exact version out.")

    @staticmethod
    def _path_problem(path: str) -> str:
        clean = path.replace("\\", "/")
        if _NOT_A_PATH.search(clean):
            return f"`{path}` is not the path of one file in the project."
        if clean.startswith(("/", "~")) or re.match(r"[A-Za-z]:", clean) or ".." in clean.split("/"):
            return f"`{path}` is outside the project folder."
        return ""

    def _there(self, path: str, key: str, made: set[str], after: Effects) -> bool:
        """True when the file exists, or something before this point creates it."""
        return key in made or self.on_disk(path) or (after.angular and bool(_ANGULAR_FILES.fullmatch(key))) or any(n in key for n in after.names)

    def _named_files(self, step: "Step", after: Effects, report: Report) -> None:
        """Files that the sentences read or change, without listing them."""
        listed = {self.key(f, after) for f in [*step.files, *step.changes]}
        made = after.files | listed
        for action in step.actions:
            if not _USES_FILE.match(action):
                continue
            for path in _NAMED_FILE.findall(action):
                key = self.key(path, after)
                if not self._there(path, key, made, after) and not (after.generated and not after.angular):
                    report.problems.append(f"`{path}` does not exist, and no earlier step creates it.")
                    report.wrong.append(path)

    def _files(self, step: "Step", after: Effects, commands: list[str], report: Report) -> None:
        made = after.files | {self.key(f, after) for f in step.files}
        for path in [*step.files, *step.changes]:
            key = self.key(path, after)
            problem = self._path_problem(path)
            if problem:
                report.problems.append(problem)
                report.wrong.append(path)
            elif not re.search(r"\.[^/]+$", key):
                continue  # a folder
            elif path in step.files:
                if self.on_disk(path):
                    report.problems.append(f"`{path}` already exists. List it under files to change.")
            elif not self._there(path, key, made, after):
                if after.generated and not after.angular:
                    report.notes.append(f"`{path}`: no step creates it, but the project generator may.")
                elif any(path in c for c in commands):
                    report.notes.append(f"`{path}`: no step creates it, but a command of this step may.")
                else:
                    report.problems.append(f"`{path}` does not exist, and no earlier step creates it.")
