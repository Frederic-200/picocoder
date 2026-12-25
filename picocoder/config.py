"""Settings for picocoder: defaults < saved settings < PICOCODER_* environment variables < CLI flags."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from picocoder import __version__
from picocoder.settings import load_auto, load_ctx, load_models, load_steps

DEFAULT_BASE_URL = "http://127.0.0.1:11434"  # "localhost" costs 2 s per connection on Windows: it tries IPv6 first
# Best at reasoning and tool use in our tests, and it answers directly with think=false (qwen3:4b does not).
DEFAULT_MODEL = "qwen3.5:4b"
FALLBACK_MODEL = "qwen3:4b"
# plan is for /plan and /interview: qwen3.5:4b took longer for a plan and got a step wrong
DEFAULT_MODELS = {"talk": DEFAULT_MODEL, "plan": FALLBACK_MODEL, "code": DEFAULT_MODEL}
DEFAULT_NUM_CTX = 4096
RECOMMENDED_MAX_CTX = 6144
MIN_CTX = 2048
MAX_CTX = 32768
# Tool rounds before "Continue? y/N". 12 stopped real work every few minutes (2026-12-20); 0 means no limit.
DEFAULT_MAX_STEPS = 40
MAX_MAX_STEPS = 1000
RULES_FILES = (".picocoderrules", "AGENTS.md", "AGENT.md")  # matched in any letter case
RULES_MAX_CHARS = 1600


class Config(BaseModel):
    """Runtime configuration. Mutable at runtime (slash commands, ephemeral think)."""

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    ollama_base_url: str = DEFAULT_BASE_URL
    model_name: str = DEFAULT_MODEL  # the one in use now
    models: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_MODELS))  # one per job
    settings_file: Path | None = None  # where /model saves; None: nowhere
    num_ctx: int = Field(default=DEFAULT_NUM_CTX, ge=MIN_CTX, le=MAX_CTX)
    max_read_lines: int = Field(default=200, ge=10, le=2000)
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=0, le=MAX_MAX_STEPS)  # 0: no limit
    think_mode: bool = False
    ephemeral_think: bool = False
    auto_approve_edits: bool = False
    auto_approve_shell: bool = False  # Auto ALL: every command runs without asking
    auto_safe_shell: bool = False  # Auto ON: commands on the safe list run without asking
    shell_timeout: int = Field(default=60, ge=1, le=3600)
    workspace_root: Path = Field(default_factory=lambda: Path.cwd().resolve())
    rules_text: str = ""
    rules_source: str = ""

    @property
    def effective_think(self) -> bool:
        return self.think_mode or self.ephemeral_think

    @property
    def max_reply_tokens(self) -> int:
        """Reply cap (num_predict): half the context, so a looping model cannot run forever."""
        return self.num_ctx // 2

    def think_label(self) -> str:
        if self.think_mode:
            return "ON"
        if self.ephemeral_think:
            return "AUTO-1"
        return "OFF"


def clamp_ctx(value: int) -> int:
    """Clamp a context size into the supported range."""
    return max(MIN_CTX, min(MAX_CTX, int(value)))


def ctx_note(value: int) -> str:
    """Said above RECOMMENDED_MAX_CTX. Measured on the Ryzen 7 7730U laptop with 16 GB (2026-12-19)."""
    return (f"num_ctx {value:,} is above {RECOMMENDED_MAX_CTX:,}: qwen3.5:4b used about 3.4 GB at 10,000 "
            "(about 3.1 GB at 4,096) on a 16 GB laptop. Lower it if memory runs out.")


def parse_steps(text: object) -> int | None:
    """A step limit from text: a whole number, or off/none (0, no limit). None when it is neither."""
    if isinstance(text, bool):
        return None
    if isinstance(text, int):
        return text if text >= 0 else None
    word = str(text).strip().lower()
    if word in {"off", "none", "no", "unlimited"}:
        return 0
    try:
        value = int(word)
    except ValueError:
        return None
    return value if value >= 0 else None


def steps_label(value: int) -> str:
    return "off" if value == 0 else f"{value:,}"


def truncate_rules(text: str, limit: int = RULES_MAX_CHARS) -> str:
    """Cut rules text to `limit` chars, preferring a line break, and mark the cut."""
    text = text.strip()
    if len(text) <= limit:
        return text
    marker = "\n[...rules truncated]"
    room = limit - len(marker)
    cut = text[:room]
    newline = cut.rfind("\n")
    if newline >= room // 2:
        cut = cut[:newline]
    return cut.rstrip() + marker


def find_file(folder: Path, name: str) -> Path | None:
    """The file directly in `folder` called `name` in any letter case, with its real spelling."""
    try:
        matches = sorted(p for p in folder.iterdir() if p.name.lower() == name.lower() and p.is_file())
    except OSError:
        return None
    return matches[0] if matches else None


def load_rules(workspace_root: Path) -> tuple[str, str]:
    """Return (rules_text, source_filename) from the first of RULES_FILES that has text, or ("", "")."""
    for wanted in RULES_FILES:
        candidate = find_file(workspace_root, wanted)
        if candidate is not None:
            name = candidate.name
            try:
                raw = candidate.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            text = truncate_rules(raw)
            if text:
                return text, name
    return "", ""


def _env_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    try:
        return int(value.strip())
    except ValueError:
        return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="picocoder",
        description=(
            "Lightweight local coding agent for Ollama (qwen3.5:4b / qwen2.5-coder:3b). "
            "Run without a task for the interactive REPL, with a task for one-shot mode, "
            "or pipe text in: python app.py 2>&1 | picocoder \"fix this traceback\""
        ),
    )
    parser.add_argument("task", nargs="*", help="One-shot task. Omit to start the interactive REPL.")
    parser.add_argument("--model", "-m", help=f"Ollama model (default {DEFAULT_MODEL}; env PICOCODER_MODEL).")
    parser.add_argument(
        "--ctx",
        type=int,
        help=f"Context window num_ctx (default {DEFAULT_NUM_CTX}, recommended up to {RECOMMENDED_MAX_CTX}; env PICOCODER_NUM_CTX).",
    )
    parser.add_argument("--url", help=f"Ollama base URL (default {DEFAULT_BASE_URL}; env PICOCODER_OLLAMA_URL).")
    parser.add_argument(
        "--max-steps",
        help=f"Tool rounds per message before asking to continue, or off (default {DEFAULT_MAX_STEPS}; env PICOCODER_MAX_STEPS; /steps saves it).",
    )
    parser.add_argument("--max-read-lines", type=int, help="Hard cap of lines per read_file call (default 200).")
    parser.add_argument("--think", action="store_true", help="Start with persistent thinking ON.")
    parser.add_argument("--auto-edit", action="store_true", help="Auto-approve file edits (never shell commands).")
    parser.add_argument(
        "--dangerously-auto-shell",
        action="store_true",
        help="Run shell commands WITHOUT asking. Only use in a disposable workspace.",
    )
    parser.add_argument("--resume", action="store_true", help="Pick a saved conversation of this project to continue.")
    parser.add_argument("--continue", dest="continue_session", action="store_true", help="Continue the newest saved conversation of this project.")
    parser.add_argument("--version", action="version", version=f"picocoder {__version__}")
    return parser


def auto_values(mode: str) -> dict[str, bool]:
    """off: everything asks. on: edits and safe commands run alone. all: everything runs alone."""
    return {"auto_approve_edits": mode in {"on", "all"}, "auto_safe_shell": mode in {"on", "all"}, "auto_approve_shell": mode == "all"}


def auto_label(config: "Config") -> str:
    if config.auto_approve_shell:
        return "ALL"
    if config.auto_safe_shell:
        return "ON"
    return "EDITS" if config.auto_approve_edits else "OFF"


def load_config(
    args: argparse.Namespace | None = None,
    env: Mapping[str, str] | None = None,
    workspace_root: Path | None = None,
    settings_file: Path | None = None,
) -> tuple[Config, list[str]]:
    """Build a Config from saved models + env + CLI args. Returns (config, warnings)."""
    env = os.environ if env is None else env
    warnings: list[str] = []
    root = (workspace_root or Path.cwd()).resolve()

    values: dict = {"workspace_root": root}

    url = env.get("PICOCODER_OLLAMA_URL") or env.get("PICOCODER_OLLAMA_BASE_URL")
    if url:
        values["ollama_base_url"] = url
    models = dict(DEFAULT_MODELS)
    if settings_file is not None:
        saved, warning = load_models(settings_file)
        models.update(saved)
        values["settings_file"] = settings_file
        values.update(auto_values(load_auto(settings_file)))
        if warning:
            warnings.append(warning)
        saved_ctx, warning = load_ctx(settings_file)
        if warning:
            warnings.append(warning)
        elif saved_ctx is not None:
            values["num_ctx"] = saved_ctx
        saved_steps, warning = load_steps(settings_file)
        if warning:
            warnings.append(warning)
        elif saved_steps is not None:
            values["max_steps"] = saved_steps
    for_this_session = (args.model if args is not None and args.model else env.get("PICOCODER_MODEL") or "").strip()
    if for_this_session:
        models["talk"] = models["code"] = for_this_session
    values["models"] = models
    values["model_name"] = models["talk"]
    for key, field in (
        ("PICOCODER_NUM_CTX", "num_ctx"),
        ("PICOCODER_MAX_READ_LINES", "max_read_lines"),
    ):
        raw = env.get(key)
        parsed = _env_int(raw)
        if raw is not None and parsed is None:
            warnings.append(f"Ignoring {key}={raw!r}: not an integer.")
        elif parsed is not None:
            values[field] = parsed
    raw_steps = env.get("PICOCODER_MAX_STEPS")
    if raw_steps is not None and raw_steps.strip():
        parsed_steps = parse_steps(raw_steps)
        if parsed_steps is None:
            warnings.append(f"Ignoring PICOCODER_MAX_STEPS={raw_steps!r}: not a whole number or off.")
        else:
            values["max_steps"] = parsed_steps
    think_env = _env_bool(env.get("PICOCODER_THINK"))
    if think_env is not None:
        values["think_mode"] = think_env

    if args is not None:
        if args.url:
            values["ollama_base_url"] = args.url
        if args.ctx is not None:
            values["num_ctx"] = args.ctx
        if args.max_steps is not None:
            parsed_steps = parse_steps(args.max_steps)
            if parsed_steps is None:
                warnings.append(f"Ignoring --max-steps {args.max_steps!r}: not a whole number or off.")
            else:
                values["max_steps"] = parsed_steps
        if args.max_read_lines is not None:
            values["max_read_lines"] = args.max_read_lines
        if args.think:
            values["think_mode"] = True
        if args.auto_edit:
            values["auto_approve_edits"] = True
        if args.dangerously_auto_shell:
            values.update(auto_values("all"))  # for this run only: not saved

    if "num_ctx" in values:
        requested = values["num_ctx"]
        values["num_ctx"] = clamp_ctx(requested)
        if values["num_ctx"] != requested:
            warnings.append(f"num_ctx {requested} is out of range; using {values['num_ctx']}.")
        typed_now = (args is not None and args.ctx is not None) or _env_int(env.get("PICOCODER_NUM_CTX")) is not None
        if values["num_ctx"] > RECOMMENDED_MAX_CTX and typed_now:  # a saved value was explained when /ctx saved it
            warnings.append(ctx_note(values["num_ctx"]))
    if "max_steps" in values and values["max_steps"] > MAX_MAX_STEPS:
        warnings.append(f"max steps {values['max_steps']} is above {MAX_MAX_STEPS}; using {MAX_MAX_STEPS}.")
        values["max_steps"] = MAX_MAX_STEPS
    if "max_read_lines" in values:
        values["max_read_lines"] = max(10, min(2000, values["max_read_lines"]))
    values["ollama_base_url"] = values.get("ollama_base_url", DEFAULT_BASE_URL).rstrip("/")

    rules_text, rules_source = load_rules(root)
    values["rules_text"] = rules_text
    values["rules_source"] = rules_source
    return Config(**values), warnings


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)
