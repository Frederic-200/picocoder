"""Replace the older part of a chat with a short summary, so it fits the context and nothing important is lost.

The model writes only the facts. File names come from the recorded tool calls and the last request is copied,
because a small model leaves files out and listed finished requests as open.
"""

from __future__ import annotations

import json
from typing import Any

from picocoder.context_manager import total_tokens
from picocoder.skills.base import clean_list, json_object, one_line, text_list

MIN_TOKENS = 300  # below this a summary saves nothing
SUMMARY_START = "Summary of the earlier chat:"
SUMMARY_REPLY = "Understood. I will continue from this summary."
SUMMARY_SCHEMA = json_object(facts=text_list(1, 10))
SUMMARY_PROMPT = (
    "Compress this chat so the work can go on without it. facts: every decision, rule, number, name and result that still "
    "matters, one short sentence each. "
    "Keep exact names and numbers. Drop small talk. Reply in JSON."
)


def split_at_last_request(messages: list[dict[str, Any]]) -> int:
    """Index of the latest user message. Cutting there never separates a tool call from its result."""
    return max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=len(messages))


def worth_compressing(messages: list[dict[str, Any]]) -> bool:
    return len(messages) > 2 and total_tokens(messages) >= MIN_TOKENS


def transcript(messages: list[dict[str, Any]], max_chars: int) -> str:
    """The chat as plain text. Long messages are shortened equally, an earlier summary stays whole."""
    names = {"user": "User", "assistant": "Assistant", "tool": "Tool result"}
    fair = max(120, max_chars // max(1, len(messages)))
    out = []
    for m in messages:
        content = str(m.get("content") or "")
        for call in m.get("tool_calls") or []:
            fn = call.get("function", {})
            content += f" [used {fn.get('name')} {json.dumps(fn.get('arguments', {}), ensure_ascii=False)[:100]}]"
        if not content.strip():
            continue
        limit = 2500 if content.startswith(SUMMARY_START) else min(fair, 300) if m.get("role") == "tool" else max(fair, 400)
        out.append(f"{names.get(m.get('role', ''), 'Note')}: {one_line(content, limit)}")
    return "\n".join(out)[-max_chars:]


def files_touched(messages: list[dict[str, Any]]) -> list[str]:
    """Paths used by the file tools, plus those named by an earlier summary."""
    found: list[str] = []
    for m in messages:
        for line in str(m.get("content") or "").splitlines():
            if line.startswith("Files: ") and str(m["content"]).startswith(SUMMARY_START):
                found += line.removeprefix("Files: ").split(", ")
        for call in m.get("tool_calls") or []:
            args = call.get("function", {}).get("arguments", {})
            if isinstance(args, dict) and args.get("path"):
                found.append(str(args["path"]))
    return list(dict.fromkeys(found))


def build_summary(data: dict[str, Any] | None, messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """The messages that replace `messages`, or None when the summary is unusable or not shorter."""
    facts = clean_list((data or {}).get("facts"), 250)
    if not facts:
        return None
    lines = [SUMMARY_START] + [f"- {f}" for f in facts]
    files = files_touched(messages)[-12:]
    if files:
        lines.append("Files: " + ", ".join(files))
    asked = [str(m.get("content")) for m in messages if m.get("role") == "user" and not str(m.get("content")).startswith(SUMMARY_START)]
    if asked:
        lines.append(f"Last request before this summary: {one_line(asked[-1], 300)}")
    summary = [{"role": "user", "content": "\n".join(lines)}, {"role": "assistant", "content": SUMMARY_REPLY}]
    return summary if total_tokens(summary) < total_tokens(messages) else None
