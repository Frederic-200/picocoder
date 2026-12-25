"""Which shell commands Auto ON may run without asking. Code decides, never the model; anything unknown asks."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from picocoder.safety import is_inside

# Commands that only look at things.
_LOOK = {
    "dir", "ls", "gci", "get-childitem", "get-content", "gc", "cat", "type", "pwd", "get-location", "test-path",
    "select-string", "findstr", "where", "where.exe", "get-command", "tree", "echo", "write-output", "write-host",
    "cd", "chdir", "set-location", "sl",
}
_FOLDER = {"mkdir", "md"}
_GIT = {"status", "log", "diff", "show", "init", "add", "commit", "rev-parse", "--version", "version"}
_NPM = {"install", "i", "ci", "add", "list", "ls", "test", "t", "-v", "--version", "version", "view", "outdated"}
_NPM_SCRIPTS = {"build", "test", "lint"}
_NG = {"build", "b", "test", "t", "lint", "version", "v", "--version", "generate", "g"}
_PIP = {"install", "list", "show", "--version", "freeze", "check"}
_VERSION = {"-v", "--version", "-version", "version"}

_RISK_WORDS = {
    "remove-item": "deletes files", "rm": "deletes files", "del": "deletes files", "erase": "deletes files",
    "rmdir": "deletes folders", "rd": "deletes folders", "ri": "deletes files",
    "move-item": "moves files", "mv": "moves files", "move": "moves files", "rename-item": "renames files", "ren": "renames files",
    "set-content": "writes a file", "add-content": "writes a file", "out-file": "writes a file", "copy-item": "copies files",
    "curl": "uses the network", "wget": "uses the network", "invoke-webrequest": "uses the network", "iwr": "uses the network",
    "invoke-restmethod": "uses the network", "az": "changes cloud resources",
    "gcloud": "changes cloud resources", "vercel": "changes cloud resources", "amplify": "changes cloud resources",
    "invoke-expression": "runs hidden code", "iex": "runs hidden code", "start-process": "starts a program",
    "stop-process": "stops a program", "taskkill": "stops a program", "format": "can erase a disk",
}


# Help that only prints text. `git --help`, `git help` and `npm help <word>` open a browser on Windows, so not those.
_HELP_LAST = {
    "aws": {"help"}, "npm": {"--help", "-h"}, "pip": {"--help", "-h"}, "git": {"-h"},
    "terraform": {"-help", "--help", "-h"}, "ng": {"--help", "-h"},
}
_PLAIN = re.compile(r"[a-z][a-z0-9-]*")
_AWS_VALUE_GLOBALS = {
    "--region", "--profile", "--output", "--query", "--endpoint-url", "--color", "--ca-bundle", "--cli-read-timeout",
    "--cli-connect-timeout", "--cli-binary-format", "--cli-error-format",
}
_AWS_READS = re.compile(r"(?:describe|list|get|head)-[a-z0-9-]+|wait")


def help_only(command: str, root: Path) -> bool:
    """True for a known tool, plain subcommand words and a help word, nothing else: it only prints text."""
    parts = statements(command)
    if len(parts) != 1 or re.search(r"[`$(){}<>&|;]", command):
        return False
    w = [a.lower() for a in words(parts[0])]
    if not w:
        return False
    tool, rest = re.sub(r"\.(?:cmd|exe|ps1|bat)$", "", w[0]), w[1:]
    if tool in {"python", "python3", "py"} and rest[:2] == ["-m", "pip"]:
        tool, rest = "pip", rest[2:]
    if tool == "pip3":
        tool = "pip"
    if tool == "npx" and rest[:1] in (["ng"], ["@angular/cli"]):
        tool, rest = "ng", rest[1:]
    if tool == "ng" and not any((root / "node_modules" / ".bin" / f"ng{ext}").is_file() for ext in ("", ".cmd")):
        return False  # only the project's own Angular CLI, so nothing is downloaded or a different version run
    if tool == "terraform" and not shutil.which("terraform"):
        return False
    if tool == "pip" and rest[:1] == ["help"] and len(rest) <= 2 and all(_PLAIN.fullmatch(a) for a in rest):
        return True
    if tool not in _HELP_LAST or not rest or rest[-1] not in _HELP_LAST[tool]:
        return False
    return all(_PLAIN.fullmatch(a) for a in rest[:-1])


def _aws_risk(args: list[str]) -> str:
    """Why an `aws` command asks: reading the account is told apart from changing it."""
    if args in (["--version"], ["version"]):
        return ""
    plain, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a.startswith("--"):
            skip = a in _AWS_VALUE_GLOBALS
        else:
            plain.append(a)
    service, command = (plain + ["", ""])[:2]
    if service == "configure":
        return "it changes your AWS settings"
    if _AWS_READS.fullmatch(command) or (service, command) in {("s3", "ls"), ("sts", "get-caller-identity")}:
        return "it reads your AWS account"
    return "changes cloud resources"


def words(statement: str) -> list[str]:
    """The words of one statement, with quotes taken off."""
    return [a or b or c for a, b, c in re.findall(r'"([^"]*)"|\'([^\']*)\'|(\S+)', statement)]


def statements(command: str) -> list[str]:
    """Split at ; && || and | outside quotes. A part in braces or brackets is not split, and so is never safe."""
    out, quote, start, i = [], "", 0, 0
    while i < len(command):
        c = command[i]
        if quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif command.startswith(("&&", "||"), i):
            out.append(command[start:i])
            start = i = i + 2
            continue
        elif c in ";|\n":
            out.append(command[start:i])
            start = i + 1
        i += 1
    return [s.strip() for s in out + [command[start:]] if s.strip()]


LONG_TIMEOUT = 600  # creating a project or installing packages takes minutes
_SLOW = {
    "npm": {"install", "i", "ci", "add", "update", "upgrade"}, "yarn": {"install", "add", "upgrade", ""},
    "pnpm": {"install", "i", "add", "update", "up"}, "ng": {"new", "add", "build", "b", "update", "generate", "g"},
    "pip": {"install"}, "pip3": {"install"}, "git": {"clone"}, "terraform": {"init", "plan", "apply"},
    "dotnet": {"restore", "build"},
}


def slow_command(command: str) -> bool:
    """True when a part of the command usually takes minutes: installs, new projects, builds, clones."""
    for statement in statements(command):
        w = [x.lower().removesuffix(".cmd").removesuffix(".exe") for x in words(statement)]
        if w[:3] in (["python", "-m", "pip"], ["py", "-m", "pip"]):
            w = ["pip", *w[3:]]
        if w[:2] == ["npx", "ng"]:
            w = w[1:]
        if not w:
            continue
        if w[0] == "npx" or w[:3] == ["npm", "run", "build"]:
            return True
        sub = next((x for x in w[1:] if not x.startswith("-")), "")
        if w[0] in _SLOW and sub in _SLOW[w[0]]:
            return True
    return False


def risk(command: str, root: Path) -> str:
    """Empty when Auto ON may run it alone, otherwise why it asks."""
    if help_only(command, root):
        return ""
    if re.search(r"`|\$\(|\{|\}", _unquoted(command)):
        return "it runs code inside the command"
    if re.search(r"(?<![-\d])>", _unquoted(command)):
        return "it writes into a file"
    for statement in statements(command):
        why = _statement_risk(statement, root)
        if why:
            return why
    return ""


def _unquoted(command: str) -> str:
    return re.sub(r"'[^']*'", "''", command)  # text in single quotes is literal in PowerShell


def _statement_risk(statement: str, root: Path) -> str:
    w = words(statement)
    if not w:
        return ""
    name = re.sub(r"\.(?:cmd|exe|ps1|bat)$", "", w[0].lower())
    args = [a.lower() for a in w[1:]]
    for arg in w[1:]:
        if _outside(arg, root):
            return f"it uses a path outside the project ({arg})"
    if name == "aws":
        return _aws_risk(args)
    if name in _RISK_WORDS:
        return _RISK_WORDS[name]
    if name in _LOOK or name in _FOLDER:
        return ""
    if name == "new-item":
        kind = next((args[i + 1] for i, a in enumerate(args[:-1]) if a in {"-itemtype", "-type"}), "")
        return "" if kind == "directory" else "it makes a file"
    if name == "git":
        sub = args[0] if args else ""
        if sub == "help" or "--help" in args:
            return "it opens the git manual in your browser (`git <command> -h` prints it here)"
        if sub == "branch" and not any(a in {"-d", "-m", "--delete", "--move", "-f", "--force"} for a in args[1:]):
            return ""
        if sub == "remote" and args[1:] in ([], ["-v"]):
            return ""
        return "" if sub in _GIT else f"`git {sub}` can change or send your history"
    if name in {"npm", "pnpm", "yarn"}:
        sub = args[0] if args else ""
        if sub in {"run", "run-script"}:
            return "" if args[1:2] and args[1] in _NPM_SCRIPTS else "it runs a project script"
        return "" if sub in _NPM or sub in _NPM_SCRIPTS else f"`{name} {sub}` is not on the safe list"
    if name == "npx":
        rest = [a for a in args if a not in {"-y", "--yes"}]
        tool = re.sub(r"@[\d.^~]+$", "", rest[0]) if rest else ""
        if tool in {"ng", "@angular/cli"}:
            return "" if rest[1:2] and rest[1] in _NG else "this Angular command is not on the safe list"
        if tool in {"ngc", "tsc"} or rest[1:] in (["-v"], ["--version"]):
            return ""
        return "npx downloads and runs a program"
    if name == "ng":
        return "" if args[:1] and args[0] in _NG else "this Angular command is not on the safe list"
    if name in {"python", "python3", "py"}:
        if args[:1] and args[0] in _VERSION | {"-v", "--version"}:
            return ""
        if args[:2] == ["-m", "pytest"] or (args[:2] == ["-m", "pip"] and args[2:3] and args[2] in _PIP):
            return ""
        return "it runs a Python program"
    if name in {"pip", "pip3"}:
        return "" if args[:1] and args[0] in _PIP else "this pip command is not on the safe list"
    if name == "pytest":
        return ""
    if name in {"node", "tsc", "ngc", "dotnet", "java", "go", "cargo"} and args[:1] and args[0] in _VERSION:
        return ""
    return "it is not on the safe list"


def _outside(arg: str, root: Path) -> bool:
    text = arg.strip().strip("\"'")
    if not text or text.startswith("-"):
        return False
    looks_like_path = re.match(r"^(?:[A-Za-z]:[\\/]|\\\\|~|/)", text) or ".." in re.split(r"[\\/]", text)
    if not looks_like_path:
        return False
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = root / path
    return not is_inside(path, root)
