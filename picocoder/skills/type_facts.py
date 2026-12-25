"""Real declarations for library errors, read from the type files in node_modules.

A small model repairs `result.path does not exist on type UploadDataWithPathOutput` from memory, and writes the same
wrong code again. Here code finds what the type really is, by following the package's own exports, and gives it the lines.
Only files inside the project are read, and nothing is fetched.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

FACT_CHARS = 1200  # about 340 tokens of a 4,096 context
MAX_FILES = 600
SECONDS = 1.5
PACKAGE_HOPS = 2  # aws-amplify/storage -> @aws-amplify/storage is one
MAX_EXPORTS = 40
MAX_BLOCK = 700
MAX_FILE_BYTES = 2_000_000
ERROR_CHARS = 900  # real types are chains of aliases: follow the names while one error's facts stay this short
MAX_DECLARATIONS = 8
EXPORT_CHARS = 400  # so one long export list does not push the types out

TYPE_CODES = frozenset({"2339", "2551", "2353", "2345", "2554"})
EXPORT_CODES = frozenset({"2305", "2724", "2614"})

_CODE = re.compile(r"\bTS(\d{4,5})\b")
_LINE = re.compile(r"^line (\d+):")
_MODULE = re.compile(r"'\"([^\"]+)\"'")
_QUOTED = re.compile(r"'([^']+)'")
_TYPE_NAME = re.compile(r"\b[A-Z][A-Za-z0-9_]*\b")
_CALL = re.compile(r"\b([A-Za-z_$][\w$]*)\s*(?:<[^()]*>)?\s*\(")
_FROM = re.compile(r"""(?:\bfrom|\bimport|\brequire\()\s*['"]([^'"]+)['"]""")
_EXPORT_FROM = re.compile(r"""\bexport\s+(?:type\s+)?(?:\*(?:\s+as\s+\w+)?|\{([^}]*)\})\s*from\s*['"]([^'"]+)['"]""")
_EXPORT_LIST = re.compile(r"\bexport\s+(?:type\s+)?\{([^}]*)\}\s*;")
_EXPORT_DECL = re.compile(
    r"^\s*export\s+(?:declare\s+)?(?:default\s+)?(?:abstract\s+)?(?:async\s+)?"
    r"(?:interface|type|class|enum|function|const|let|var|namespace)\s+([A-Za-z_$][\w$]*)", re.MULTILINE,
)
_COMMENT = re.compile(r"/\*.*?\*/|^\s*//[^\n]*\n", re.DOTALL | re.MULTILINE)
_BUILT_IN = frozenset(
    "Promise Array ReadonlyArray Record Partial Required Readonly Pick Omit Exclude Extract NonNullable ReturnType Parameters "
    "Awaited Map Set Date Error Function Object String Number Boolean Symbol RegExp Uint8Array ArrayBuffer Blob File "
    "FileList Event HTMLElement Element Node Window Document Observable Subscription EventEmitter Signal".split()
)


@dataclass
class Fact:
    name: str
    where: str  # package and file name, for the reader
    text: str


def error_lines(errors: list[str]) -> set[int]:
    return {int(m[1]) for e in errors if (m := _LINE.match(e))}


class TypeFacts:
    """Finds declarations for the errors of one file. One object per repair; it stops at its file and time limits."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.modules = (self.root / "node_modules").resolve()
        self.read_files = 0
        self.deadline = time.monotonic() + SECONDS
        self.cache: dict[Path, str] = {}
        self.walked: dict[str, list[Path]] = {}

    # -- the public part --------------------------------------------------------------------------------------------
    def for_errors(self, path: str, text: str, errors: list[str]) -> dict[str, list[Fact]]:
        """Error -> the facts found for it. Errors that are not about a library get nothing."""
        imports = [s for s in _FROM.findall(text) if not s.startswith(".")]
        lines = text.splitlines()
        found: dict[str, list[Fact]] = {}
        for error in errors:
            code = _CODE.search(error)
            if not code:
                continue
            facts: list[Fact] = []
            if code[1] in EXPORT_CODES:
                module = _MODULE.search(error)
                if module:
                    facts = self.exports_of(module[1], path)
            elif code[1] in TYPE_CODES:
                names = self.names_in_error(code[1], error, lines)
                facts = self.declarations(names, imports, path)
            if facts:
                found[error] = facts
        return found

    def names_in_error(self, code: str, error: str, lines: list[str]) -> list[str]:
        quoted = _QUOTED.findall(_MODULE.sub("", error))
        if code == "2554":  # Expected 1 arguments, but got 2: the called function is on the line
            m = _LINE.match(error)
            line = lines[int(m[1]) - 1] if m and 0 < int(m[1]) <= len(lines) else ""
            return [n for n in dict.fromkeys(_CALL.findall(line)) if n not in {"if", "for", "while", "switch", "return", "function"}][-2:]
        if code in {"2339", "2551"}:  # Property 'x' does not exist on type 'T'
            kinds = quoted[1:2]
        elif code == "2353":  # ... 'key' does not exist in type 'T'
            kinds = quoted[1:2]
        else:  # 2345: Argument of type 'A' is not assignable to parameter of type 'P'
            kinds = quoted[1:2] or quoted[:1]
        return [n for k in kinds for n in dict.fromkeys(_TYPE_NAME.findall(k)) if n not in _BUILT_IN]

    @staticmethod
    def render(found: dict[str, list[Fact]], limit: int = FACT_CHARS) -> str:
        """The facts for a prompt, each declaration once, cut to `limit` characters."""
        head = "Real declarations from the installed type files. Use these names and shapes, not memory:"
        parts, room, seen = [head], limit - len(head), set()
        for fact in (f for facts in found.values() for f in facts):
            key = (fact.name, fact.text)
            if key in seen:
                continue
            seen.add(key)
            block = f"// {fact.where}\n{fact.text}"
            if room < 120:
                break
            if len(block) + 1 > room:
                block = block[: room - 2] + "…"
            parts.append(block)
            room -= len(block) + 1
        return "\n".join(parts) if len(parts) > 1 else ""

    # -- declarations -----------------------------------------------------------------------------------------------
    def declarations(self, names: list[str], imports: list[str], path: str) -> list[Fact]:
        if not names:
            return []
        facts: list[Fact] = []
        wanted, size = list(dict.fromkeys(names)), 0
        done: set[str] = set()
        while wanted and size < ERROR_CHARS and len(facts) < MAX_DECLARATIONS and not self.out_of_time():
            name = wanted.pop(0)
            if name in done:
                continue
            done.add(name)
            fact = self.find(name, imports, path)
            if not fact:
                continue
            facts.append(fact)
            size += len(fact.text)
            own = set()  # type parameters such as Result in TransferTask<Result> are no types to look up
            for group in re.findall(rf"\b{re.escape(name)}\s*<([^>=]*)", fact.text):
                own |= {p.strip().split()[0] for p in group.split(",") if p.strip()}
            for other in dict.fromkeys(_TYPE_NAME.findall(fact.text)):
                if other not in done and other not in _BUILT_IN and other not in own and other not in wanted:
                    wanted.append(other)
        return facts

    def find(self, name: str, imports: list[str], path: str) -> Fact | None:
        pattern = re.compile(
            rf"^[ \t]*(?:export\s+)?(?:declare\s+)?(?:default\s+)?(?:abstract\s+)?"
            rf"(?P<kind>interface|type|class|enum|function|const|let|var|namespace)\s+{re.escape(name)}\b", re.MULTILINE,
        )
        for spec in imports:
            if spec not in self.walked:  # walked once per repair; each name then only reads the texts again
                self.walked[spec] = list(self.walk(spec))
            for file in self.walked[spec]:
                hit = self.cut(self.text(file), pattern)
                if hit:
                    return Fact(name, self.where(file), hit)
        for file in self.project_files(path):  # a type of the project itself
            hit = self.cut(self.text(file), pattern)
            if hit:
                return Fact(name, self.where(file), hit)
        return None

    @staticmethod
    def cut(text: str, pattern: re.Pattern) -> str:
        """The declarations that match, with their body; overloads of a function together."""
        blocks = []
        for m in pattern.finditer(text):
            start, i, depth, opened = m.start(), m.end(), 0, False
            ends_with_brace = m["kind"] in {"interface", "class", "enum", "namespace"}
            while i < len(text) and i - start < MAX_BLOCK * 3:
                c = text[i]
                if c in "{([":
                    depth += 1
                    opened = opened or c == "{"
                elif c in "})]":
                    depth -= 1
                    if depth == 0 and c == "}" and ends_with_brace and opened:
                        i += 1
                        break
                elif c == ";" and depth == 0 and not ends_with_brace:
                    i += 1
                    break
                elif c == "\n" and depth == 0 and not ends_with_brace and i > m.end() and text[i - 1] not in "=|&,(<:":
                    nxt = text[i + 1:i + 3].lstrip()
                    if not nxt.startswith(("|", "&", "=", ")", ">")):
                        break
                i += 1
            block = _COMMENT.sub("", text[start:i]).strip()
            block = re.sub(r"\n\s*\n", "\n", block)
            blocks.append(block[:MAX_BLOCK])
            if len(blocks) == 3:
                break
        return "\n".join(blocks)

    # -- exports ----------------------------------------------------------------------------------------------------
    def exports_of(self, spec: str, path: str) -> list[Fact]:
        files = self.entry(spec, path)
        if not files:
            return []
        names: list[str] = []
        queue, seen = [(f, 0) for f in files], set()
        while queue and len(names) < MAX_EXPORTS * 2 and not self.out_of_time():
            file, hop = queue.pop(0)
            if file in seen:
                continue
            seen.add(file)
            text = self.text(file)
            names += _EXPORT_DECL.findall(text)
            for group in _EXPORT_LIST.findall(text):
                names += self.listed(group)
            for group, target in _EXPORT_FROM.findall(text):
                if group:
                    names += self.listed(group)
                    continue  # named re-exports are listed; no need to open the file
                bare = not target.startswith(".")
                if bare and hop >= PACKAGE_HOPS:
                    continue
                for nxt in self.entry(target, file.as_posix(), base=file.parent):
                    queue.append((nxt, hop + bare))
        names = [n for n in dict.fromkeys(names) if n != "default"]
        if not names:
            return []
        head, shown = f"// '{spec}' exports: ", []
        for name in names[:MAX_EXPORTS]:
            if len(head) + len(", ".join([*shown, name])) > EXPORT_CHARS - 20:
                break
            shown.append(name)
        more = f" (and {len(names) - len(shown)} more)" if len(names) > len(shown) else ""
        return [Fact(spec, f"exports of '{spec}'", f"{head}{', '.join(shown)}{more}")]

    @staticmethod
    def listed(group: str) -> list[str]:
        out = []
        for part in group.split(","):
            part = re.sub(r"^\s*type\s+", "", part.strip())
            if part:
                out.append(part.split(" as ")[-1].strip())
        return [n for n in out if re.fullmatch(r"[A-Za-z_$][\w$]*", n)]

    # -- files ------------------------------------------------------------------------------------------------------
    def walk(self, spec: str):
        """The type files of one import, in the order its exports lead to them: relative files and up to two more packages."""
        queue = [(f, 0) for f in self.entry(spec, "")]
        seen: set[Path] = set()
        while queue and not self.out_of_time():
            file, hop = queue.pop(0)
            if file in seen:
                continue
            seen.add(file)
            yield file
            for target in _FROM.findall(self.text(file)):
                bare = not target.startswith(".")
                if bare and (hop >= PACKAGE_HOPS or target.split("/")[0] in {"tslib", "rxjs"}):
                    continue
                for nxt in self.entry(target, "", base=file.parent):
                    if nxt not in seen:
                        queue.append((nxt, hop + bare))

    def entry(self, spec: str, path: str, base: Path | None = None) -> list[Path]:
        """The .d.ts files that an import name points to, inside the project only."""
        if spec.startswith("."):
            start = base or (self.root / path).parent
            return [f for f in self.candidates(start / spec) if f]
        parts = spec.split("/")
        size = 2 if spec.startswith("@") else 1
        if len(parts) < size:
            return []
        folder = self.inside(self.modules / "/".join(parts[:size]))
        if not folder or not folder.is_dir():
            return []
        sub = "/".join(parts[size:])
        info = self.package(folder)
        typed = self.export_types(info.get("exports"), "./" + sub if sub else ".")
        if typed:
            return [f for f in self.candidates(folder / typed) if f]
        if not sub:
            for key in ("types", "typings"):
                if isinstance(info.get(key), str):
                    return [f for f in self.candidates(folder / info[key]) if f]
            return [f for f in self.candidates(folder / "index") if f]
        inner = self.package(folder / sub)
        for key in ("types", "typings"):
            if isinstance(inner.get(key), str):
                return [f for f in self.candidates(folder / sub / inner[key]) if f]
        return [f for f in self.candidates(folder / sub) if f]

    @staticmethod
    def export_types(exports, key: str) -> str:
        if not isinstance(exports, dict):
            return ""
        node = exports.get(key) if any(k.startswith(".") for k in exports) else (exports if key == "." else None)

        def types_in(n) -> str:
            if isinstance(n, str):
                return n if n.endswith(".d.ts") else ""
            if isinstance(n, dict):
                if isinstance(n.get("types"), str):
                    return n["types"]
                for v in n.values():
                    found = types_in(v)
                    if found:
                        return found
            return ""

        return types_in(node)

    def candidates(self, target: Path) -> list[Path]:
        name = target.name
        stem = re.sub(r"\.(?:d\.ts|ts|js|mjs|cjs)$", "", name)
        options = [target] if name.endswith((".d.ts", ".ts")) else []
        options += [target.with_name(stem + ".d.ts"), target.with_name(stem + ".ts"), target / "index.d.ts", target / "index.ts"]
        for option in options:
            safe = self.inside(option)
            if safe and safe.is_file():
                return [safe]
        return []

    def inside(self, path: Path) -> Path | None:
        try:
            real = path.resolve()
        except OSError:
            return None
        return real if real == self.root or self.root in real.parents else None

    def package(self, folder: Path) -> dict:
        file = folder / "package.json"
        try:
            data = json.loads(file.read_text(encoding="utf-8-sig")) if file.is_file() else {}
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def project_files(self, path: str):
        src = self.root / "src"
        if not src.is_dir():
            return
        for file in sorted(src.rglob("*.ts")):
            if self.out_of_time():
                return
            if file.name.endswith(".spec.ts") or "node_modules" in file.parts:
                continue
            if file.relative_to(self.root).as_posix() != path:
                yield file

    def text(self, file: Path) -> str:
        if file in self.cache:
            return self.cache[file]
        self.read_files += 1
        try:
            text = file.read_text(encoding="utf-8", errors="replace") if file.stat().st_size <= MAX_FILE_BYTES else ""
        except OSError:
            text = ""
        self.cache[file] = text
        return text

    def where(self, file: Path) -> str:
        try:
            rel = file.relative_to(self.modules).as_posix()
        except ValueError:
            return file.relative_to(self.root).as_posix()
        parts = rel.split("/")
        size = 2 if rel.startswith("@") else 1
        return f"{'/'.join(parts[:size])}: {parts[-1]}"

    def out_of_time(self) -> bool:
        return self.read_files >= MAX_FILES or time.monotonic() > self.deadline


def library_facts(root: Path, path: str, text: str, errors: list[str]) -> dict[str, list[Fact]]:
    try:
        return TypeFacts(root).for_errors(path, text, errors)
    except (OSError, ValueError, RecursionError):
        return {}  # a strange package must never stop a repair
