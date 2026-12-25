"""Commands checked by code against what the installed tools really accept, before anyone is asked.

A small model writes CLI flags from memory (`aws cognito create-user-pool --pool-id`). The AWS CLI ships
an offline index of every service, command and flag for its own tab completion, so code can tell what
does not exist in about a millisecond, without the network and without a 150,000-character help page.
"""

from __future__ import annotations

import difflib
import re
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SUBCOMMANDS = {tool: frozenset(names.split()) for tool, names in {
    "npm": "access add adduser audit bugs c cache ci cit clean-install completion config create dedupe deprecate diff "
           "dist-tag docs doctor edit exec explain explore find-dupes fund get help help-search hook i info init innit "
           "install install-ci-test install-test issues it link list ll ln login logout ls org outdated owner pack ping pkg "
           "prefix profile prune publish query r rebuild remove repo restart rm root run run-script sbom search set show "
           "shrinkwrap star stars start stop t team test token trust un undeprecate uninstall unlink unpublish unstar up "
           "update upgrade v version view whoami why x",
    "ng": "add analytics b build cache completion config deploy dev e e2e extract-i18n g generate help lint "
          "make-this-awesome mcp n new run s serve t test update v version",
    "git": "add am apply archive bisect blame branch bundle checkout cherry-pick clean clone commit config describe diff "
           "fetch format-patch fsck gc grep help init lfs log ls-files ls-remote ls-tree maintenance merge mergetool mv notes "
           "pull push range-diff rebase reflog remote repack reset restore rev-list rev-parse revert rm shortlog show "
           "show-ref sparse-checkout stash status submodule switch symbolic-ref tag update-index update-ref version worktree",
    "pip": "cache check completion config debug download freeze hash help index inspect install list lock search show "
           "uninstall wheel",
    "amplify": "add analytics api auth codegen configure console custom delete diagnose env export function geo help hosting "
               "import init interactions logout mock notifications override plugin predictions project publish pull push "
               "remove run serve status storage uninstall update upgrade version xr",
    "docker": "ai attach bake build builder buildx checkpoint commit compose config container context cp create debug desktop "
              "diff events exec export extension help history image images import info init inspect kill load login logout "
              "logs manifest mcp model network node offload pass pause plugin port ps pull push rename restart rm rmi run "
              "sandbox save sbom scout search secret service stack start stats stop swarm system tag top trust unpause "
              "update version volume wait",
    "dotnet": "add build build-server clean dev-certs ef format fsi help list msbuild new nuget pack package publish "
              "reference remove restore run sdk sln solution store test tool user-secrets vstest watch workload",
}.items()}
CHECKED_TOOLS = frozenset({"npm", "ng", "git", "pip"})  # run_shell checks these subcommands; plans check all of SUBCOMMANDS
FLAG_CHARS = 600
HELP_CHARS = 1500
_NO_ARGS = frozenset({"cli-input-json", "cli-input-yaml", "generate-cli-skeleton"})  # these give or skip the arguments
_TOKEN = re.compile(r"""(?:[^\s"']|"[^"]*"|'[^']*')+""")


def words(command: str) -> list[str]:
    """The command as words, with `python -m pip` read as `pip`, `npm.cmd` as `npm` and `npx ng` as `ng`."""
    w = [t.strip("\"'") for t in _TOKEN.findall(command)]
    if not w:
        return []
    w[0] = re.sub(r"\.(?:exe|cmd|ps1|bat)$", "", w[0].lower())
    if w[0] in {"python", "python3", "py"}:
        rest = w[2:] if len(w) > 1 and re.match(r"-\d", w[1]) else w[1:]
        if rest[:2] == ["-m", "pip"]:
            return ["pip", *rest[2:]]
    if w[0] == "pip3":
        w[0] = "pip"
    if w[0] == "npx":
        cli = next((i for i, a in enumerate(w[:4]) if a == "ng" or a.startswith("@angular/cli")), 0)
        if cli and w[cli + 1:] and w[cli + 1] not in {"new", "n"}:  # creating a project is read as it is written
            return ["ng", *w[cli + 1:]]
    return w


def closest(word: str, names: Iterable[str], before: str) -> str:
    """ " Did you mean ...?" for a misspelled command, or nothing."""
    names = sorted(names)
    near = difflib.get_close_matches(word, names, 5, 0.6)
    near = [n for n in names if n.startswith(f"create-{word}")][:1] or near  # plans mostly create things
    return f" Did you mean `{before} {near[0]}`?" if near else ""


# -- the AWS CLI's own index ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Flag:
    name: str
    required: bool = False
    kind: str = "string"
    positional: bool = False


class AwsCommands:
    """Every command and flag that the installed AWS CLI ships for its own completion."""

    def __init__(self, index: Path | None = None):
        if index is None and (exe := shutil.which("aws")):
            index = Path(exe).parent / "awscli" / "data" / "ac.index"
        self.index = index if index and index.is_file() else None

    def _rows(self, sql: str, *values: str) -> list[tuple] | None:
        """None when the index is missing or cannot answer."""
        if self.index is None:
            return None
        try:
            db = sqlite3.connect(f"{self.index.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
            try:
                return db.execute(sql, values).fetchall()
            finally:
                db.close()
        except sqlite3.Error:
            return None

    def below(self, parent: str) -> list[str]:
        """The commands of "aws" or of a service such as "aws.s3". Empty when the list cannot answer."""
        return [r[0] for r in self._rows("select command from command_table where parent = ?", parent) or []]

    def services_with(self, command: str) -> list[str]:
        rows = self._rows("select parent from command_table where command = ? order by parent", command) or []
        return [r[0][4:] for r in rows if r[0].count(".") == 1]

    def flags(self, parent: str, command: str) -> list[Flag] | None:
        """The flags of one command (`parent` "aws.cognito-idp", `command` "create-user-pool"); the global
        ones are parent "" and command "aws". None when the index has no flags."""
        rows = self._rows(
            "select argname, required, type_name, positional_arg from param_table where parent = ? and command = ?",
            parent, command)
        if rows is None:
            return None
        return [Flag(r[0], bool(r[1]), r[2] or "string", str(r[3]) == "1") for r in rows]


@dataclass
class AwsTarget:
    """Where an `aws` command points: service, command and, for groups like `wait`, the command below."""
    label: str = ""  # "aws cognito-idp create-user-pool"
    parent: str = ""
    name: str = ""
    rest: tuple[str, ...] = ()
    problem: str = ""
    group: list[str] | None = None  # the commands below, when the words stop at a service or a group


def aws_target(aws: AwsCommands, w: list[str]) -> AwsTarget | None:
    """None when the index cannot answer, or the words name no service (`aws --version`)."""
    services = aws.below("aws")
    if not services:
        return None
    kinds = {f.name: f.kind for f in aws.flags("", "aws") or []}
    i = 1
    while i < len(w) and w[i].startswith("--"):  # global flags first, as in `aws --region x s3 ls`
        name = w[i][2:].split("=", 1)[0]
        i += 1 if "=" in w[i] or kinds.get(name, "boolean") == "boolean" else 2
    rest = w[i:]
    if not rest or rest[0] == "help":
        return AwsTarget("aws", group=services) if rest else None
    if not re.match(r"[a-z]", rest[0]):
        return None
    service = rest[0]
    if service not in services:
        return AwsTarget(problem=f"`aws {service}` does not exist.{closest(service, services, 'aws')}")
    known = aws.below(f"aws.{service}")
    if len(rest) < 2 or rest[1] == "help" or not re.match(r"[a-z]", rest[1]):
        return AwsTarget(f"aws {service}", group=known)
    command = rest[1]
    if known and command not in known:
        near = [s for s in aws.services_with(command) if s in service or service in s]  # `aws s3api mb` is `aws s3 mb`
        hint = f" Did you mean `aws {near[0]} {command}`?" if near else closest(command, known, f"aws {service}")
        return AwsTarget(problem=f"`aws {service} {command}` does not exist.{hint}")
    below = aws.below(f"aws.{service}.{command}")
    if below:  # a group such as `aws ecr wait <waiter>`
        more = rest[2:]
        if not more or more[0] == "help" or not re.match(r"[a-z]", more[0]):
            return AwsTarget(f"aws {service} {command}", group=below)
        if more[0] not in below:
            hint = closest(more[0], below, f"aws {service} {command}")
            return AwsTarget(problem=f"`aws {service} {command} {more[0]}` does not exist.{hint}")
        return AwsTarget(f"aws {service} {command} {more[0]}", f"aws.{service}.{command}", more[0], tuple(more[1:]))
    return AwsTarget(f"aws {service} {command}", f"aws.{service}", command, tuple(rest[2:]))


def real_flags(flags: list[Flag], limit: int = FLAG_CHARS) -> str:
    """`--pool-name (required), --policies, ...`, required ones first, cut at `limit` characters."""
    named = [f for f in flags if not f.positional]
    named.sort(key=lambda f: not f.required)
    parts = [f"--{f.name}" + (" (required)" if f.required else "") for f in named]
    out, used = [], 0
    for i, part in enumerate(parts):
        if out and used + len(part) + 2 > limit:
            return ", ".join(out) + f", ... and {len(parts) - i} more"
        out.append(part)
        used += len(part) + 2
    return ", ".join(out) or "(none)"


def aws_problems(aws: AwsCommands, w: list[str]) -> list[str]:
    """What does not exist in one `aws` command, with the real flags. Empty when it is fine or cannot be checked."""
    target = aws_target(aws, w)
    if target is None:
        return []
    if target.problem:
        return [target.problem]
    if target.group is not None or "help" in target.rest:
        return []
    flags = aws.flags(target.parent, target.name)
    if not flags:  # nothing known about this command's flags
        return []
    names = {f.name for f in flags} | {f.name for f in aws.flags("", "aws") or []}
    given = [a[2:].split("=", 1)[0] for a in target.rest if a.startswith("--") and len(a) > 2]
    out = []
    for flag in dict.fromkeys(given):
        if flag not in names:
            near = difflib.get_close_matches(flag, sorted(names), 1, 0.6)
            out.append(f"`--{flag}` does not exist for `{target.label}`." + (f" Did you mean `--{near[0]}`?" if near else ""))
    if not _NO_ARGS & set(given):
        missing = [f"--{f.name}" for f in flags if f.required and not f.positional and f.name not in given]
        if missing:
            out.append(f"`{target.label}` needs {', '.join(missing)}.")
    if out:
        out.append(f"Real flags of `{target.label}`: {real_flags(flags)}")
    return out


def aws_help(aws: AwsCommands, w: list[str]) -> str:
    """The answer to `aws ... help` from the index, short enough for a small context. Empty when the index cannot answer."""
    target = aws_target(aws, w)
    if target is None:
        return ""
    if target.problem:
        return target.problem
    head = "(picocoder: from the AWS CLI's own list, not the full help page.)\n"
    if target.group is not None:
        names = sorted(target.group)
        text = ", ".join(names)
        if len(text) > HELP_CHARS:
            text = text[:HELP_CHARS].rsplit(", ", 1)[0] + f", ... ({len(names)} in all)"
        return f"{head}Commands of `{target.label}`: {text}"
    flags = aws.flags(target.parent, target.name)
    if flags is None:
        return ""
    return f"{head}Flags of `{target.label}`: {real_flags(flags, HELP_CHARS)}"


# -- whole commands ------------------------------------------------------------------------------------

def command_problems(command: str, aws: AwsCommands) -> list[str]:
    """Commands and flags that do not exist, in each statement of a shell command."""
    from picocoder.command_safety import statements  # here, because command_safety imports safety

    out: list[str] = []
    for statement in statements(command):
        w = words(statement)
        if not w:
            continue
        tool = w[0]
        if tool == "aws":
            out += aws_problems(aws, w)
        elif tool in CHECKED_TOOLS and len(w) > 1 and re.fullmatch(r"[a-z][a-z-]*", w[1]):
            sub = w[1]
            if sub not in SUBCOMMANDS[tool] and not shutil.which(f"{tool}-{sub}"):
                out.append(f"`{tool} {sub}` does not exist.{closest(sub, SUBCOMMANDS[tool], tool)}")
    return out
