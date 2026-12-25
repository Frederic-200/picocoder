"""Token estimation, status bar, language-agnostic repo outline and template-safe pruning."""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any

from picocoder.config import Config, auto_label

IGNORE_DIRS = frozenset(
    {
        ".git", "node_modules", "__pycache__", ".venv", "venv", ".picocoder", ".microcode", "dist", "build",
        ".vs", "bin", "obj", ".pytest_cache", ".mypy_cache", ".idea", ".vscode", ".tox", ".next",
    }
)

OUTLINE_EXTENSIONS = frozenset(
    {
        ".py", ".js", ".ts", ".tsx", ".ps1", ".sh", ".bat", ".go", ".rs", ".c", ".cpp", ".h",
        ".cs", ".java", ".rb", ".php", ".md", ".toml", ".yaml", ".yml", ".json",
    }
)

OUTLINE_MAX_FILE_BYTES = 512 * 1024
PRUNE_THRESHOLD = 0.75
KEEP_RECENT = 6


# -- tokens -----------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.5))


def message_tokens(message: dict[str, Any]) -> int:
    text = str(message.get("content") or "")
    if message.get("thinking"):
        text += str(message["thinking"])
    if message.get("tool_calls"):
        text += json.dumps(message["tool_calls"], ensure_ascii=False)
    return estimate_tokens(text) + 4  # small per-message template overhead


def total_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(message_tokens(m) for m in messages)


def format_status(config: Config, used_tokens: int, processor: str = "") -> str:
    runs_on = f" ({processor})" if processor else ""
    return (
        f"[Model: {config.model_name}{runs_on} | Think: {config.think_label()} | "
        f"Context: {used_tokens:,} / {config.num_ctx:,} tk | "
        f"Auto: {auto_label(config)}]"
    )


# -- outline ------------------------------------------------------------------

_CODE_PATTERNS = [
    re.compile(r"^(?:async\s+def|def|class)\s+\w+"),  # python (top level)
    re.compile(r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\*?\s+[\w$]+"),  # js/ts
    re.compile(r"^(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+\w+"),
    re.compile(r"^(?:export\s+)?(?:declare\s+)?(?:interface|type|enum)\s+\w+"),
    re.compile(r"^export\s+(?:const|let|var)\s+\w+"),
    re.compile(r"^const\s+\w+\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>"),
    re.compile(r"^function\s+[\w-]+", re.IGNORECASE),  # powershell / js
    re.compile(r"^func\s+(?:\([^)]*\)\s*)?\w+"),  # go
    re.compile(r"^type\s+\w+\s+(?:struct|interface)"),  # go
    re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|mod)\b"),  # rust
    re.compile(r"^\s{0,4}(?:public|private|protected|internal)\s.*\b(?:class|interface|enum|struct|record)\s+\w+"),
    re.compile(r"^\s{0,4}(?:public|private|protected|internal|static)[\w<>\[\],\s]*\s\w+\s*\([^;]*$"),  # c#/java methods
    re.compile(r"^(?:static\s+|inline\s+)*[A-Za-z_][\w\s\*:<>,]*\s\**\w+\s*\([^;]*\)\s*\{?\s*$"),  # c/c++
    re.compile(r"^(?:struct|typedef\s+struct|namespace)\s+\w+"),
    re.compile(r"^(?:module|class|def)\s+[\w:.?!]+"),  # ruby
    re.compile(r"^(?:abstract\s+|final\s+)?(?:class|interface|trait)\s+\w+|^function\s+\w+"),  # php
    re.compile(r"^[A-Za-z_][\w-]*\s*\(\)\s*\{"),  # sh function
    re.compile(r"^:[A-Za-z_]\w*"),  # bat label
]
_MD_HEADER = re.compile(r"^#{1,3}\s+\S")
_TOML_TABLE = re.compile(r"^\[\[?[^\]]+\]\]?\s*$")
_YAML_KEY = re.compile(r"^[A-Za-z_][\w.-]*\s*:")
_C_KEYWORDS = re.compile(r"^(?:if|for|while|switch|return|else|do)\b")


def _outline_file(path: Path) -> list[str]:
    ext = path.suffix.lower()
    try:
        if path.stat().st_size > OUTLINE_MAX_FILE_BYTES:
            return []
        with path.open("rb") as fh:
            head = fh.read(4096)
        if b"\x00" in head:
            return []
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    if ext == ".json":
        return []
    entries: list[str] = []
    for num, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if ext == ".md":
            matched = bool(_MD_HEADER.match(line))
        elif ext == ".toml":
            matched = bool(_TOML_TABLE.match(line))
        elif ext in {".yaml", ".yml"}:
            matched = bool(_YAML_KEY.match(line))
        else:
            if _C_KEYWORDS.match(line.strip()):
                continue
            matched = any(p.match(line) for p in _CODE_PATTERNS)
        if matched:
            sig = line.strip().rstrip("{").rstrip(":").strip()
            if len(sig) > 80:
                sig = sig[:77] + "..."
            entries.append(f"  L{num}: {sig}")
    return entries


def iter_files(root: Path, extensions: frozenset[str] | None = None):
    """Yield files under root (sorted, deterministic), skipping ignored directories."""
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.endswith(".egg-info"))
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if extensions is None or p.suffix.lower() in extensions:
                yield p


def get_repo_outline(root_path: Path | str, max_tokens: int = 400, workspace_root: Path | None = None) -> str:
    """Compact symbol map of code/text files under root_path, capped at max_tokens."""
    root = Path(root_path).resolve()
    base = workspace_root.resolve() if workspace_root else (root if root.is_dir() else root.parent)
    if not root.exists():
        return f"ERROR: path not found: {root_path}"
    lines: list[str] = []
    note = "... (outline truncated; call repo_outline on a subfolder)"
    max_tokens = max(20, max_tokens - estimate_tokens(note) - 1)  # always leave room for the note
    used = 0
    files_seen = 0
    truncated = False
    for f in iter_files(root, OUTLINE_EXTENSIONS):
        files_seen += 1
        try:
            label = f.relative_to(base).as_posix()
        except ValueError:
            label = f.as_posix()
        block = [label] + _outline_file(f)
        block_text = "\n".join(block)
        cost = estimate_tokens(block_text)
        if used + cost > max_tokens:
            # try to fit the header and as many symbols as possible
            partial = [label]
            for sym in block[1:]:
                if used + estimate_tokens("\n".join(partial + [sym])) > max_tokens:
                    break
                partial.append(sym)
            if len(partial) > 1 or used + estimate_tokens(label) <= max_tokens:
                lines.extend(partial)
            truncated = True
            break
        lines.extend(block)
        used += cost
    if files_seen == 0:
        return "(no outline-able source files found)"
    if truncated:
        lines.append(note)
    return "\n".join(lines)


# -- pruning -------------------------------------------------------------------

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
PLACEHOLDER_PREFIX = "[Pruned earlier "


def _group_messages(messages: list[dict[str, Any]]) -> list[list[int]]:
    """Group indices from 2 onward into atomic units.

    An assistant message with tool_calls owns every following `tool` message.
    Stray tool messages (no owner) attach to the previous group.
    """
    groups: list[list[int]] = []
    for i in range(2, len(messages)):
        role = messages[i].get("role")
        if role == "tool" and groups:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _tool_call_for(messages: list[dict[str, Any]], group: list[int], tool_index: int) -> tuple[str, str]:
    owner = messages[group[0]]
    calls = owner.get("tool_calls") or []
    if tool_index < len(calls):
        fn = calls[tool_index].get("function", {})
        name = fn.get("name", "tool")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        first = ""
        if isinstance(args, dict):
            for key in ("path", "directory", "command", "query"):
                if key in args:
                    first = str(args[key])
                    break
        return name, first
    return messages[group[0] + 1 + tool_index].get("tool_name", "tool"), ""


def make_placeholder(name: str, arg: str, content: str) -> str:
    n_lines = content.count("\n") + 1
    arg_txt = repr(arg[:60]) if arg else ""
    return f"[Pruned earlier {name}({arg_txt}) output ({n_lines} lines) to free context]"


def prune_messages(
    messages: list[dict[str, Any]],
    num_ctx: int,
    threshold: float = PRUNE_THRESHOLD,
    keep_recent: int = KEEP_RECENT,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return (new_messages, stats). Never splits assistant(tool_calls) from its tool results."""
    msgs = copy.deepcopy(messages)
    budget = int(num_ctx * threshold)
    stats = {"before": total_tokens(msgs), "compressed": 0, "evicted": 0, "after": 0}
    if stats["before"] <= budget or len(msgs) <= 2:
        stats["after"] = stats["before"]
        return msgs, stats

    groups = _group_messages(msgs)
    recent_start = max(2, len(msgs) - keep_recent)
    old_groups = [g for g in groups if g[-1] < recent_start]

    # Phase 1: compress old tool output and strip old <think> blocks.
    for g in old_groups:
        tool_idx = 0
        for i in g:
            m = msgs[i]
            if m.get("role") == "tool":
                content = str(m.get("content") or "")
                if not content.startswith(PLACEHOLDER_PREFIX):
                    name, arg = _tool_call_for(msgs, g, tool_idx)
                    placeholder = make_placeholder(name, arg, content)
                    if len(placeholder) < len(content):
                        m["content"] = placeholder
                        stats["compressed"] += 1
                tool_idx += 1
            elif m.get("role") == "assistant":
                content = str(m.get("content") or "")
                stripped = _THINK_BLOCK.sub("", content)
                if stripped != content:
                    m["content"] = stripped
                    stats["compressed"] += 1
                if m.pop("thinking", None):
                    stats["compressed"] += 1

    # Phase 2: evict whole oldest groups until under budget.
    drop: set[int] = set()
    current = total_tokens(msgs)
    for g in old_groups:
        if current <= budget:
            break
        current -= sum(message_tokens(msgs[i]) for i in g)
        drop.update(g)
        stats["evicted"] += 1
    if drop:
        msgs = [m for i, m in enumerate(msgs) if i not in drop]
    stats["after"] = total_tokens(msgs)
    return msgs, stats


def check_pairing(messages: list[dict[str, Any]]) -> bool:
    """True if every assistant(tool_calls) is followed by exactly len(tool_calls) tool messages
    and no tool message appears without such an owner."""
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "tool":
            return False
        if m.get("role") == "assistant" and m.get("tool_calls"):
            n = len(m["tool_calls"])
            following = messages[i + 1 : i + 1 + n]
            if len(following) != n or any(f.get("role") != "tool" for f in following):
                return False
            i += 1 + n
            continue
        i += 1
    return True
