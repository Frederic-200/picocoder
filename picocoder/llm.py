"""Ollama streaming client, dual <think> handling, tool-call normalizer and loop guard."""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import httpx

from picocoder.cancel import cancellable
from picocoder.config import Config
from picocoder.tools import TOOL_NAMES, TOOL_SCHEMAS

EventFn = Callable[[str, str], None]  # (kind: "think" | "content", text)

# Ollama sends nothing while the model writes a tool call: one large write_file at about 7 tokens/s
# on CPU can take minutes (a 900-token main.tf hit the old 120 s limit). Ctrl+C still stops at once.
SILENCE_SECONDS = 600.0
HTTP_TIMEOUT = httpx.Timeout(connect=10.0, read=SILENCE_SECONDS, write=30.0, pool=10.0)


def timeout_message(started: bool) -> str:
    minutes = round(SILENCE_SECONDS / 60)
    if started:
        why = "The model may still have been writing a very large file in one tool call. Ask for a smaller file or fewer parts at once."
    else:
        why = "The model may still have been loading. If it repeats, lower the ctx or use a smaller model."
    return f"Ollama sent nothing for {minutes} minutes, so picocoder stopped waiting. {why}"


class OllamaError(Exception):
    """A clean, user-presentable Ollama failure (no traceback needed)."""


class OllamaTimeout(OllamaError):
    """Ollama went silent. `started` tells whether any part of the reply had arrived."""

    def __init__(self, message: str, started: bool):
        super().__init__(message)
        self.started = started


# -- thinking stream parser ---------------------------------------------------------

class ThinkStreamParser:
    """State machine that splits streamed text into think/content segments.

    Handles <think> and </think> tags split across arbitrary chunk boundaries, and a bare
    </think> (some templates pre-open the think block) by treating text before it as thinking.
    """

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self) -> None:
        self.in_think = False
        self.buf = ""
        self.seen_open = False

    @staticmethod
    def _partial_suffix(buf: str, tags: Iterable[str]) -> int:
        best = 0
        for tag in tags:
            for k in range(min(len(tag) - 1, len(buf)), 0, -1):
                if tag.startswith(buf[-k:]):
                    best = max(best, k)
                    break
        return best

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while self.buf:
            if self.in_think:
                idx = self.buf.find(self.CLOSE)
                if idx != -1:
                    if idx:
                        out.append(("think", self.buf[:idx]))
                    self.buf = self.buf[idx + len(self.CLOSE):]
                    self.in_think = False
                    continue
                keep = self._partial_suffix(self.buf, [self.CLOSE])
                kind = "think"
            else:
                o = self.buf.find(self.OPEN)
                c = self.buf.find(self.CLOSE) if not self.seen_open else -1
                if c != -1 and (o == -1 or c < o):
                    # bare </think>: everything before it was reasoning
                    if c:
                        out.append(("think", self.buf[:c]))
                    self.buf = self.buf[c + len(self.CLOSE):]
                    self.seen_open = True
                    continue
                if o != -1:
                    if o:
                        out.append(("content", self.buf[:o]))
                    self.buf = self.buf[o + len(self.OPEN):]
                    self.in_think = True
                    self.seen_open = True
                    continue
                tags = [self.OPEN] if self.seen_open else [self.OPEN, self.CLOSE]
                keep = self._partial_suffix(self.buf, tags)
                kind = "content"
            emit = self.buf[: len(self.buf) - keep]
            if emit:
                out.append((kind, emit))
            self.buf = self.buf[len(self.buf) - keep:]
            break
        return _merge(out)

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        out = [("think" if self.in_think else "content", self.buf)]
        self.buf = ""
        return out


def _merge(segments: list[tuple[str, str]]) -> list[tuple[str, str]]:
    merged: list[tuple[str, str]] = []
    for kind, text in segments:
        if merged and merged[-1][0] == kind:
            merged[-1] = (kind, merged[-1][1] + text)
        else:
            merged.append((kind, text))
    return merged


def split_thinking(text: str) -> tuple[str, str]:
    """Non-streaming helper: (thinking, content) from a full string."""
    p = ThinkStreamParser()
    segs = p.feed(text) + p.flush()
    think = "".join(t for k, t in segs if k == "think")
    content = "".join(t for k, t in segs if k == "content")
    return think, content


# -- tool calls ------------------------------------------------------------------------

@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    broken: bool = False  # cut off or malformed: never run, one retry per turn

    def as_message_call(self) -> dict[str, Any]:
        return {"function": {"name": self.name, "arguments": self.arguments}}


_ALIASES = {
    "file_path": "path", "filepath": "path", "filename": "path", "target_file": "path", "file": "path",
    "old_str": "search_block", "old_text": "search_block", "search": "search_block", "find": "search_block",
    "original": "search_block", "old": "search_block", "old_string": "search_block",
    "new_str": "replace_block", "new_text": "replace_block", "replace": "replace_block",
    "replacement": "replace_block", "new": "replace_block", "new_string": "replace_block",
    "cmd": "command", "powershell": "command", "script": "command", "shell": "command",
    "pattern": "query", "regex": "query", "term": "query", "text_query": "query", "search_query": "query",
    "contents": "content", "file_content": "content", "text": "content", "code": "content",
    "start": "start_line", "line_start": "start_line", "from_line": "start_line",
    "end": "end_line", "line_end": "end_line", "to_line": "end_line",
    "depth": "max_depth",
}
_INT_FIELDS = ("start_line", "end_line", "max_depth")
_SCHEMA_PROPS = {s["function"]["name"]: set(s["function"]["parameters"]["properties"]) for s in TOOL_SCHEMAS}


def _coerce_int(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        if re.fullmatch(r"[+-]?\d+\.0*", s):
            return int(float(s))
    return value


def normalize_args(tool_name: str, args: Any) -> dict[str, Any]:
    """Map small-model argument hallucinations to canonical names, coerce ints, drop unknown keys."""
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    allowed = _SCHEMA_PROPS.get(tool_name)
    out: dict[str, Any] = {}
    # canonical keys first so they win over aliases
    for key, value in args.items():
        if allowed is None or key in allowed:
            out[key] = value
    for key, value in args.items():
        if allowed is not None and key in allowed:
            continue
        canon = _ALIASES.get(key, key)
        if tool_name == "list_files" and key in {"dir", "path", "folder", "directory_path"}:
            canon = "directory"
        elif tool_name in {"search_code", "repo_outline"} and key in {"dir", "directory", "folder"}:
            canon = "path"
        elif key == "dir":
            canon = "path"
        if (allowed is None or canon in allowed) and canon not in out:
            out[canon] = value
    for f in _INT_FIELDS:
        if f in out:
            out[f] = _coerce_int(out[f])
    return out


_XML_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_UNCLOSED = re.compile(r"<tool_call>\s*(\{.*\})\s*$", re.DOTALL)
_JSON = json.JSONDecoder(strict=False)  # models often put raw newlines inside JSON strings
_FENCE_OPEN = re.compile(r"^```(?:json|JSON)?\s*")
_FENCE_ANY = re.compile(r"```(?:json|JSON)?")
_CALL_START = re.compile(r'^\{\s*"(?:name|tool|tool_name|function)"\s*:\s*(?:\{\s*"name"\s*:\s*)?"(\w+)"')


def _broken_call(name: str) -> ToolCall:
    if name in {"create_file", "edit_file"}:
        detail = "Nothing was written. Send it again with much shorter content (under 40 lines)."
    else:
        detail = "It did not run. Send it again as one short, valid tool call."
    return ToolCall(name, error=f"ERROR: this {name} request was cut off or was not valid JSON. {detail}", broken=True)


def _broken_json_call(text: str) -> ToolCall | None:
    """A reply that starts as a call to one of our tools but whose JSON is cut off or invalid."""
    body = _FENCE_OPEN.sub("", text.strip(), count=1)
    m = _CALL_START.match(body)
    if not m or m.group(1) not in TOOL_NAMES:
        return None
    try:
        _JSON.raw_decode(body)
    except ValueError:
        return _broken_call(m.group(1))
    return None


def _load_json_obj(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text, strict=False)
    except ValueError:
        start = text.find("{")
        if start == -1:
            raise
        obj, _ = _JSON.raw_decode(text[start:])
        return obj


def _call_from_obj(obj: Any) -> ToolCall:
    if not isinstance(obj, dict):
        return ToolCall("invalid_tool_call", error="ERROR: tool call must be a JSON object with name and arguments.")
    if "function" in obj and isinstance(obj["function"], dict):
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
    if not name or not isinstance(name, str):
        return ToolCall("invalid_tool_call", error="ERROR: tool call is missing a 'name'.")
    name = name.strip()
    return ToolCall(name, normalize_args(name, args))


def parse_tool_calls(native: list[dict[str, Any]] | None, content: str) -> tuple[list[ToolCall], str]:
    """Return (tool_calls, cleaned_content). Native first, then <tool_call> XML, then a JSON-only reply."""
    calls: list[ToolCall] = []
    if native:
        for item in native:
            calls.append(_call_from_obj(item))
        return calls, content.strip()

    blocks = _XML_CALL.findall(content)
    cleaned = _XML_CALL.sub("", content)
    if not blocks:
        m = _XML_UNCLOSED.search(content)
        if m:
            blocks = [m.group(1)]
            cleaned = content[: m.start()]
    if blocks:
        for raw in blocks:
            try:
                calls.append(_call_from_obj(_load_json_obj(raw)))
            except ValueError as exc:
                calls.append(_broken_json_call(raw) or ToolCall(
                    "invalid_tool_call", error=f"ERROR: could not parse tool call JSON: {exc}. Use valid JSON.", broken=True
                ))
        return calls, cleaned.strip()
    before, tag, after = content.partition("<tool_call>")
    if tag:
        broken = _broken_json_call(after)
        if broken is not None:
            return [broken], before.strip()

    stripped = content.strip()
    call = _first_json_call(stripped)
    if call is None:
        call = _broken_json_call(stripped)
    if call is not None:
        return [call], ""
    return [], stripped


def _first_json_call(text: str) -> ToolCall | None:
    """First tool call of a reply made only of JSON calls (optionally fenced), else None.

    qwen2.5-coder often writes several calls in one reply, guessing later steps before seeing any
    result. Only the first is returned: the model must see its output before choosing the next step.
    """
    body = _FENCE_OPEN.sub("", text, count=1)
    if not body.startswith("{"):
        return None
    try:
        obj, end = _JSON.raw_decode(body)
    except ValueError:
        return None
    rest = _FENCE_ANY.sub("", body[end:]).strip(" \t\r\n,;")
    if rest and not rest.startswith("{"):
        return None  # prose around the JSON: an answer, not a call
    if not isinstance(obj, dict):
        return None
    call = _call_from_obj(obj)
    return call if call.error is None and call.name in TOOL_NAMES else None


# -- loop detector ---------------------------------------------------------------------------

class LoopDetector:
    """Blocks a repeated identical tool call among the last `window` calls of a user turn."""

    MESSAGE = (
        "ERROR: Loop detected — you already called this exact tool with identical arguments. "
        "Review previous results and choose a different action."
    )

    def __init__(self, window: int = 6):
        self.recent: deque[str] = deque(maxlen=window)
        self.repeats = 0

    @staticmethod
    def key(name: str, args: dict[str, Any]) -> str:
        canonical = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha1(f"{name}\x00{canonical}".encode("utf-8")).hexdigest()

    def check(self, name: str, args: dict[str, Any]) -> bool:
        """True if this call is a repeat (and should be blocked). Records non-repeats."""
        k = self.key(name, args)
        if k in self.recent:
            self.repeats += 1
            return True
        self.recent.append(k)
        self.repeats = 0
        return False

    @property
    def stuck(self) -> bool:
        """Two blocked repeats in a row: a small model does not get out of that by itself."""
        return self.repeats >= 2

    def reset(self) -> None:
        self.recent.clear()
        self.repeats = 0


# -- long replies ------------------------------------------------------------------------------

def join_replies(first: ChatResult, more: ChatResult) -> ChatResult:
    """Join a cut-off reply with its continuation, keeping the exact text at the seam."""
    raw = (first.raw or first.content) + (more.raw or more.content)
    thinking, content = split_thinking(raw)
    native = first.thinking if first.thinking and first.thinking not in thinking else ""
    return ChatResult(
        content=content.strip(), thinking=(native + thinking).strip(), raw=raw, tool_calls=more.tool_calls,
        prompt_tokens=more.prompt_tokens, output_tokens=(first.output_tokens or 0) + (more.output_tokens or 0),
        truncated=more.truncated,
    )


def is_repeating(text: str) -> bool:
    """True when the end of a reply keeps saying the same thing (numbers are ignored)."""
    flat = re.sub(r"\d+", "", text)
    tail = flat.rstrip()[-80:]
    if len(tail) == 80 and flat[-3000:].count(tail) >= 3:
        return True
    lines = [line.strip() for line in flat.splitlines() if len(line.strip()) > 8][-12:]
    return len(lines) == 12 and len(set(lines)) <= 6


# -- client ----------------------------------------------------------------------------------

@dataclass
class ChatResult:
    content: str = ""
    thinking: str = ""
    raw: str = ""  # the reply exactly as streamed, needed to join a continued reply
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    truncated: bool = False  # hit the reply-length cap


@dataclass
class HealthResult:
    reachable: bool
    model_available: bool
    message: str
    models: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.reachable and self.model_available


def model_in(name: str, models: list[str]) -> bool:
    if name in models:
        return True
    if ":" not in name and f"{name}:latest" in models:
        return True
    return False


class OllamaClient:
    def __init__(self, config: Config, transport: httpx.BaseTransport | None = None):
        self.config = config
        self.think_supported: bool | None = None  # None = unknown, False = old protocol
        self._transport = transport
        self._http = httpx.Client(timeout=HTTP_TIMEOUT, transport=transport)

    def close(self) -> None:
        self._http.close()

    def reset(self) -> None:
        """Drop the running request, so Ollama stops working on it, and be ready for the next one."""
        old, self._http = self._http, httpx.Client(timeout=HTTP_TIMEOUT, transport=self._transport)
        old.close()

    @property
    def base(self) -> str:
        return self.config.ollama_base_url.rstrip("/")

    @cancellable
    def list_models(self) -> list[str]:
        try:
            resp = self._http.get(f"{self.base}/api/tags", timeout=httpx.Timeout(10.0))
            resp.raise_for_status()
            data = resp.json()
        except httpx.ConnectError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base}. Start the Ollama app (or run `ollama serve`) and retry."
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Ollama /api/tags failed: {exc}") from exc
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]

    def check_health(self, model: str | None = None) -> HealthResult:
        model = model or self.config.model_name
        try:
            models = self.list_models()
        except OllamaError as exc:
            return HealthResult(False, False, str(exc))
        if model_in(model, models):
            return HealthResult(True, True, f"Ollama OK, model {model} is available.", models)
        return HealthResult(
            True, False, f"Model '{model}' is not pulled. Run:  ollama pull {model}", models
        )

    def build_payload(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, think: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "stream": True,
            "options": {
                "num_ctx": self.config.num_ctx,
                "temperature": 0.2,
                "num_predict": self.config.max_reply_tokens,  # small models can loop forever without a cap
            },
            "keep_alive": "10m",
        }
        if tools:
            payload["tools"] = tools
        if self.think_supported is not False:
            payload["think"] = think
        return payload

    @cancellable
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        think: bool,
        on_event: EventFn | None = None,
    ) -> ChatResult:
        payload = self.build_payload(messages, tools, think)
        try:
            return self._send(payload, on_event)
        except _RetryWithoutThink as retry:
            if "think" in retry.body.lower():
                self.think_supported = False
            payload.pop("think", None)
            return self._send(payload, on_event, allow_retry=False)

    @cancellable
    def chat_json(
        self, model: str, messages: list[dict[str, Any]], schema: dict[str, Any], max_tokens: int = 500,
        temperature: float = 0.2,
    ) -> dict[str, Any] | None:
        """One reply forced into `schema` by Ollama. None when it is cut off or not a JSON object."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "format": schema,
            "think": False,
            "options": {"num_ctx": self.config.num_ctx, "temperature": temperature, "num_predict": max_tokens},
            "keep_alive": "10m",
        }
        try:
            result = self._send(payload, None)
        except _RetryWithoutThink:
            payload.pop("think")
            result = self._send(payload, None, allow_retry=False)
        if result.truncated:
            return None
        try:
            data = json.loads(result.content, strict=False)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    @cancellable
    def unload(self, model: str) -> None:
        """Free a model's memory. Best effort: a failure only means Ollama frees it later."""
        try:
            self._http.post(f"{self.base}/api/generate", json={"model": model, "keep_alive": 0}, timeout=10.0)
        except httpx.HTTPError:
            pass

    @cancellable
    def processor(self, model: str) -> str:
        """Where a loaded model runs: "CPU", "GPU" or the split. Empty when unknown or not loaded."""
        try:
            resp = self._http.get(f"{self.base}/api/ps", timeout=httpx.Timeout(2.0))
            resp.raise_for_status()
            loaded = resp.json().get("models") or []
        except (httpx.HTTPError, ValueError, AttributeError):
            return ""
        for item in loaded:
            if not model_in(model, [item.get("name", "")]):
                continue
            size, vram = item.get("size") or 0, item.get("size_vram") or 0
            if size <= 0:
                return ""
            gpu = round(100 * min(vram, size) / size)
            return "CPU" if gpu == 0 else "GPU" if gpu == 100 else f"CPU {100 - gpu}% / GPU {gpu}%"
        return ""

    def _send(self, payload: dict[str, Any], on_event: EventFn | None, allow_retry: bool = True) -> ChatResult:
        """Stream a reply; retry once if Ollama timed out before sending anything (slow model load)."""
        try:
            return self._stream(payload, on_event, allow_retry)
        except OllamaTimeout as exc:
            if exc.started:
                raise
            if on_event:
                on_event("retry", "")
            return self._stream(payload, on_event, allow_retry)

    def _stream(self, payload: dict[str, Any], on_event: EventFn | None, allow_retry: bool = True) -> ChatResult:
        result = ChatResult()
        parser = ThinkStreamParser()
        raw_parts: list[str] = []
        native_think: list[str] = []
        started = False

        def emit(kind: str, text: str) -> None:
            if on_event and text:
                on_event(kind, text)

        try:
            with self._http.stream("POST", f"{self.base}/api/chat", json=payload) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")
                    if resp.status_code == 400 and allow_retry and "think" in payload:
                        raise _RetryWithoutThink(body)
                    raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {_error_text(body)}")
                for line in resp.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except ValueError:
                        continue
                    started = True
                    if chunk.get("error"):
                        raise OllamaError(f"Ollama error: {chunk['error']}")
                    msg = chunk.get("message") or {}
                    if msg.get("thinking"):
                        native_think.append(msg["thinking"])
                        emit("think", msg["thinking"])
                    if msg.get("content"):
                        raw_parts.append(msg["content"])
                        for kind, text in parser.feed(msg["content"]):
                            emit(kind, text)
                    if msg.get("tool_calls"):
                        result.tool_calls.extend(msg["tool_calls"])
                    if chunk.get("done"):
                        result.prompt_tokens = chunk.get("prompt_eval_count")
                        result.output_tokens = chunk.get("eval_count")
                        result.truncated = chunk.get("done_reason") == "length"
                        break
        except httpx.ConnectError as exc:
            raise OllamaError(f"Cannot reach Ollama at {self.base}. Is it running?") from exc
        except httpx.TimeoutException as exc:
            raise OllamaTimeout(timeout_message(started), started) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"HTTP error talking to Ollama: {exc}") from exc
        for kind, text in parser.flush():
            emit(kind, text)
        # The final split is recomputed on the whole raw text: a bare </think> that arrives after
        # reasoning was already streamed as content is reclassified here (live view is cosmetic).
        result.raw = "".join(raw_parts)
        raw_think, raw_content = split_thinking(result.raw)
        result.content = raw_content.strip()
        result.thinking = ("".join(native_think) + raw_think).strip()
        return result


class _RetryWithoutThink(Exception):
    def __init__(self, body: str):
        super().__init__(body)
        self.body = body


def _error_text(body: str) -> str:
    try:
        data = json.loads(body)
        if isinstance(data, dict) and data.get("error"):
            return str(data["error"])
    except ValueError:
        pass
    return body[:300]
