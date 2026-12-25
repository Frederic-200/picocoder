"""CLI entrypoint: interactive REPL, one-shot tasks, stdin pipe mode and slash commands."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from picocoder import __version__
from picocoder.config import (
    MAX_MAX_STEPS, RECOMMENDED_MAX_CTX, Config, auto_values, clamp_ctx, ctx_note, load_config, parse_cli, parse_steps,
    steps_label,
)
from picocoder.context_manager import (
    estimate_tokens,
    format_status,
    get_repo_outline,
    PRUNE_THRESHOLD,
    message_tokens,
    prune_messages,
    total_tokens,
)
from picocoder.compress import SUMMARY_PROMPT, SUMMARY_SCHEMA, build_summary, split_at_last_request, transcript, worth_compressing
from picocoder.display import StreamView, TurnClock, closing_line, live_view, section, thinking_tail
from picocoder.skills.conflicts import MIN_WORDS, find_conflict
from picocoder.intent import forbids_files, is_question_only, job_for, wants_plan
from picocoder.llm import ChatResult, LoopDetector, OllamaClient, OllamaError, ToolCall, is_repeating, join_replies, model_in, parse_tool_calls
from picocoder.prompts import build_system_prompt
from picocoder.settings import AUTO_MODES, JOBS, SETTINGS_FILE, save_auto, save_ctx, save_models, save_steps
from picocoder.safety import AskFn, Safety, UndoManager, rel_display, resolve_path
from picocoder.sessions import Saved, SessionStore
from picocoder.skills import Skill, find_skill, skill_for_command
from picocoder.tools import (
    READ_ONLY_SCHEMAS, TOOL_SCHEMAS, WRITE_TOOLS, ToolBox, duration, named_files, one_command, powershell_form, same_name,
    tool_result_summary,
)

PIPE_MAX_CHARS = 3000
RESULT_PREVIEW_LINES = 6
TRUNCATED_KEEP_CHARS = 1500
MAX_CONTINUES = 3  # a reply cut off at the length limit is continued this often
EDITS_OFF_MESSAGE = (
    "ERROR: file edits are off because the user only asked a question. "
    "Do not change files. Answer the question in plain text from the results you already have."
)
NO_FILES_MESSAGE = (
    "ERROR: file edits are off because the user said not to create or change files. "
    "Write the whole answer in your reply as plain text instead."
)

HELP_ROWS = [
    ("/help", "Show commands and shortcuts"),
    ("/map [path]", "Print the repo outline (no LLM tokens); optionally pin it"),
    ("/think", "Toggle persistent thinking ON/OFF"),
    ("/model [job] <name>", "Choose the model for talk, plan or code (e.g. /model code qwen2.5-coder:3b)"),
    ("/ctx <int>", "Set num_ctx and remember it (e.g. /ctx 10000)"),
    ("/steps [n|off]", "Tool rounds per message before asking to continue; off = no limit (saved)"),
    ("/edit <message>", "Send a message with file edits allowed, even if it is a question"),
    ("/interview <idea>", "Be asked one question at a time, then get AGENTS.md with your answers"),
    ("/plan <what>", "Write a detailed plan step by step and save it as PLAN.md (also a handover)"),
    ("/build [step]", "Carry out PLAN.md step by step, asking before each command"),
    ("/compress", "Replace the older chat with a short summary to free context"),
    ("/undo", "Undo the latest file edit/creation (repeatable)"),
    ("/context", "Token usage, message count, files read"),
    ("/clear", "Reset conversation, loop guard and read history (the old chat stays saved)"),
    ("/resume", "Continue a saved conversation of this project (pico --resume / --continue at start)"),
    ("/auto [off|on|all]", "Auto mode: on runs edits and safe commands alone, all runs everything"),
    ("/exit, /quit", "Exit"),
]


ERROR_STREAK = 4  # tool results in a row that failed before the turn pauses, whatever the step limit
USER_REFUSALS = ("Command rejected by the user", "Edit rejected by the user", "File write rejected by the user")


def failed_result(name: str, output: str) -> bool | None:
    """True for a failed tool result, False for a good one, None for a refusal the user typed (counts neither way)."""
    if output.startswith(USER_REFUSALS):
        return None
    if output.startswith("ERROR"):
        return True
    if name == "run_shell" and output.startswith("Exit code:"):
        return output.split("\n", 1)[0].strip() != "Exit code: 0"
    return False


RECORD_FILE = "last-replies.json"
RECORD_KEEP = 5  # replies kept in the raw record
RECORD_CHARS = 20_000  # per text field of a reply


def reply_record(result: ChatResult) -> dict[str, Any]:
    """One answer from Ollama as it arrived, before any joining or cleaning."""
    return {
        "raw": result.raw[:RECORD_CHARS], "thinking": result.thinking[:RECORD_CHARS],
        "tool_calls": json.dumps(result.tool_calls, ensure_ascii=False)[:RECORD_CHARS], "cut_off": result.truncated,
    }


class App:
    def __init__(
        self,
        config: Config,
        client: OllamaClient,
        console: Console | None = None,
        ask: AskFn | None = None,
        interactive: bool = True,
    ):
        self.config = config
        self.client = client
        self.console = console or Console()
        self.interactive = interactive  # False when nobody can type answers
        self.clock = TurnClock()
        self.changed_files: list[str] = []
        self.shell_ran = False
        self.safety = Safety(config, self.console, ask)
        self._ask = self.safety.ask
        self.safety.ask = self.timed_ask
        self.undo = UndoManager(config.workspace_root)
        self.tools = ToolBox(config, self.safety, self.undo)
        self.loop = LoopDetector()
        self.stuck_on = ""
        self.pinned = ""
        self.job = "talk"  # whose model is in use: "talk" or "code"
        self.missing: set[str] = set()  # chosen models that are not pulled, reported once
        self.checked_for = 0.0  # seconds spent looking for a conflict, counted in the next turn
        self.read_only = False  # True while answering a question-only message
        self.no_files = False  # True while the message itself says not to create or change files
        self.schema_tokens = estimate_tokens(json.dumps(TOOL_SCHEMAS))
        self.messages: list[dict[str, Any]] = [self.system_message()]
        self.sessions = SessionStore(self.undo.state_dir)

    # -- state ------------------------------------------------------------------------
    def system_message(self) -> dict[str, Any]:
        return {"role": "system", "content": build_system_prompt(self.config, self.pinned, read_only=self.read_only)}

    def used_tokens(self) -> int:
        return total_tokens(self.messages) + self.schema_tokens

    def status(self) -> str:
        return format_status(self.config, self.used_tokens(), self.client.processor(self.config.model_name))

    def timed_ask(self, question: str) -> str:
        """Ask the user, without counting their thinking time as the agent's."""
        start = time.monotonic()
        try:
            return self._ask(question)
        finally:
            self.clock.waited += time.monotonic() - start

    def begin_turn(self) -> None:
        self.clock = TurnClock()
        self.clock.started -= self.checked_for
        self.checked_for = 0.0
        self.changed_files = []
        self.shell_ran = False

    def end_turn(self, edits_possible: bool = True) -> None:
        closing_line(self.console, self.clock, self.changed_files, self.shell_ran, edits_possible)

    def note_change(self, path: Any) -> None:
        name = rel_display(resolve_path(str(path), self.config.workspace_root), self.config.workspace_root)
        if name not in self.changed_files:
            self.changed_files.append(name)

    def write_file(self, name: str, content: str) -> str:
        """Create or overwrite a file for a skill, with the usual preview, approval and undo."""
        before = self.tools.modification_count
        output = self.tools.execute("create_file", {"path": name, "content": content})
        if self.tools.modification_count != before:
            self.note_change(name)
        return output

    def reset_conversation(self) -> None:
        self.pinned = ""
        self.config.ephemeral_think = False
        self.messages = [self.system_message()]
        self.loop.reset()
        self.tools.read_files_history.clear()
        self.sessions.start_new()

    # -- saved sessions ------------------------------------------------------------------
    def save_session(self) -> None:
        """Save the chat if it changed; an empty chat is not saved."""
        warning = self.sessions.save(self.messages, self.config.model_name, self.pinned)
        if warning:
            self.console.print(Text(warning, style="yellow"))

    def resume(self, saved: Saved) -> None:
        """Carry on from a saved chat. Later saves go to a new file, so the saved one stays as it was."""
        self.pinned = saved.pinned
        self.config.ephemeral_think = False
        self.messages = [self.system_message(), *saved.messages]
        self.loop.reset()
        self.tools.read_files_history.clear()
        self.sessions.start_new(title_prefix=saved.title)
        self.sessions.last_saved = json.dumps(saved.messages, ensure_ascii=False)  # saved again only once it changes
        when = time.strftime("%d %b %H:%M", time.localtime(saved.updated))
        self.console.print(Text(f"Resumed {when}: {len(saved.messages)} messages, {self.used_tokens():,} tk.", style="green"))
        if saved.model and saved.model != self.config.model_name:
            self.console.print(Text(f"That chat used {saved.model}; you are now on {self.config.model_name}.", style="dim"))
        if self.used_tokens() > int(self.config.num_ctx * PRUNE_THRESHOLD):
            self.console.print(Text(
                f"It is bigger than your context ({self.config.num_ctx:,} tk), so the older part is shortened on your next message.",
                style="yellow"))

    def choose_session(self) -> None:
        """/resume: list this project's saved chats and load the one picked."""
        c = self.console
        found, skipped = self.sessions.list()
        if skipped:
            c.print(Text(f"Skipped {skipped} damaged session file(s) in {self.sessions.dir}.", style="yellow"))
        found = [s for s in found if s.path != self.sessions.path]
        if not found:
            c.print("No saved sessions in this project.")
            return
        c.print(Text("Saved sessions hold copies of everything the model read (.picocoder/sessions/, ignored by git).", style="dim"))
        for n, s in enumerate(found, 1):
            when = time.strftime("%d %b %H:%M", time.localtime(s.updated))
            tokens = total_tokens(s.messages)
            c.print(Text(f"{n:>2}  {when}  {len(s.messages):>3} messages  {tokens:>6,} tk  {s.title}"))
        answer = self.safety.ask("Number to resume (Enter cancels): ").strip()
        if not answer.isdigit() or not 1 <= int(answer) <= len(found):
            c.print("Nothing resumed.")
            return
        self.resume(found[int(answer) - 1])

    def resume_newest(self) -> bool:
        """pico --continue: the newest saved chat, without asking. False when there is none."""
        found, _ = self.sessions.list()
        if not found:
            self.console.print("No saved sessions in this project; starting a new one.")
            return False
        self.resume(found[0])
        return True

    # -- models ------------------------------------------------------------------------
    def set_auto(self, mode: str) -> None:
        """/auto switches between off and on; /auto off|on|all chooses. The choice is saved for all projects."""
        c = self.console
        if not mode:
            mode = "off" if self.config.auto_safe_shell or self.config.auto_approve_edits else "on"
        if mode not in AUTO_MODES:
            c.print(Text("Usage: /auto [off|on|all]"))
            return
        if mode == "all" and not self.config.auto_approve_shell:
            c.print(Text(
                "Auto ALL runs every edit and every command without asking: deleting files, git push, cloud and install commands too. "
                "One wrong guess by the model cannot be stopped, and /undo does not take back what a command did.", style="bold red"))
            if not self.safety.confirm_yes_no("Turn on Auto ALL? [y/N]: "):
                c.print("Auto mode not changed.")
                return
        for key, value in auto_values(mode).items():
            setattr(self.config, key, value)
        text = {
            "off": "Auto OFF: edits and commands ask.",
            "on": "Auto ON: edits and safe commands run alone; deleting, moving, git push, network, cloud and unknown commands ask.",
            "all": "Auto ALL: everything runs without asking.",
        }[mode]
        c.print(Text(text, style="bold red" if mode == "all" else "green"))
        if self.config.settings_file is not None:
            warning = save_auto(self.config.settings_file, mode)
            if warning:
                c.print(Text(warning, style="yellow"))

    def choose_steps(self, arg: str) -> None:
        """/steps shows the limit; /steps <n|off> sets it and saves it for all projects."""
        c = self.console
        value = parse_steps(arg) if arg else None
        if value is None:
            c.print(Text(f"Usage: /steps <number|off>   (now {steps_label(self.config.max_steps)}; "
                         f"pico also pauses after {ERROR_STREAK} failed steps in a row)"))
            return
        clamped = min(value, MAX_MAX_STEPS)
        self.config.max_steps = clamped
        if clamped == 0:
            msg = ("max steps = off: a turn runs until the model is done, "
                   f"{ERROR_STREAK} failed steps in a row pause it, or you press Ctrl+C")
        else:
            msg = f"max steps = {clamped:,}" + (f" (clamped from {value:,})" if clamped != value else "")
        warning = save_steps(self.config.settings_file, clamped) if self.config.settings_file is not None else ""
        if self.config.settings_file is None:
            msg += " (this session only)"
        elif not warning:
            msg += " (saved for all projects)"
        c.print(Text(msg, style="green"))
        if warning:
            c.print(Text(warning, style="yellow"))

    def use_job(self, job: str | None) -> None:
        """Switch to the model the user chose for this job. Nothing happens when it is in use already."""
        if job is None:
            return
        self.job = job
        wanted, current = self.config.models[job], self.config.model_name
        if wanted == current or wanted in self.missing:
            return
        try:
            installed = model_in(wanted, self.client.list_models())
        except OllamaError:
            return  # the request itself will report it
        if not installed:
            self.missing.add(wanted)
            self.console.print(Text(f"{wanted}, your model for {job}, is not pulled; using {current}.", style="yellow"))
            return
        self.client.unload(current)  # both together leave a 16 GB laptop almost no free memory
        self.config.model_name = wanted
        self.client.think_supported = None
        self.console.print(Text(f"Using {wanted}, your model for {job}.", style="dim"))

    def choose_models(self, arg: str) -> None:
        """/model: show the jobs, or set the model of one job, or of talk and code together."""
        c, config = self.console, self.config
        first, _, rest = arg.partition(" ")
        job = first.lower() if first.lower() in JOBS else ""
        name = rest.strip() if job else arg
        try:
            installed = self.client.list_models()
        except OllamaError as exc:
            c.print(Text(str(exc), style="red"))
            return
        if not name:
            for each, use in (("talk", "questions and chat"), ("plan", "/plan and /interview"), ("code", "changing files")):
                missing = "" if model_in(config.models[each], installed) else "  (not pulled)"
                c.print(Text(f"{each:<5} {config.models[each]}{missing}  - {use}"))
            c.print(Text(f"In use now: {config.model_name}. Installed: {', '.join(installed) or '(none)'}", style="dim"))
            c.print(Text("Change one with /model code <name>, or talk and code together with /model <name>.", style="dim"))
            return
        if not model_in(name, installed):
            c.print(Text(f"Model '{name}' is not pulled. Run:  ollama pull {name}", style="red"))
            return
        chosen = {each: name for each in ([job] if job else ["talk", "code"])}
        config.models.update(chosen)
        self.missing.discard(name)
        c.print(Text(f"{name} is now your model for {' and '.join(chosen)}.", style="green"))
        warning = save_models(config.settings_file, chosen) if config.settings_file else ""
        if warning:
            c.print(Text(warning, style="yellow"))
        if self.job in chosen:
            self.use_job(self.job)

    def check_plan_request(self, text: str) -> str:
        """Warn about demands that exclude each other. Returns the request, with a note for the model if there are any."""
        if len(text.split()) < MIN_WORDS:
            return text
        start = time.monotonic()
        try:
            self.use_job("talk")
            with live_view(StreamView(self.console, "checking the request for contradictions")):
                conflict = find_conflict(self.client, self.config.model_name, text)
        except OllamaError:
            return text  # the check is an extra; the request itself reports what is wrong
        finally:
            self.checked_for = time.monotonic() - start
        if conflict is None:
            return text
        section(self.console, "Contradiction", self.config.model_name)
        self.console.print(Text(f"This demand may not be possible together with the others: {conflict.demand}", style="yellow"))
        self.console.print(Text(conflict.effect))
        self.console.print(Text("Continuing with this in mind. Press Ctrl+C to stop and change your request.", style="dim"))
        return f"{text}\n\n{conflict.note()}"

    # -- turn loop ---------------------------------------------------------------------
    def stream_once(self, think: bool) -> ChatResult:
        view = StreamView(self.console)
        tools = READ_ONLY_SCHEMAS if self.read_only else TOOL_SCHEMAS
        parts: list[dict[str, Any]] = []
        with live_view(view):
            result = self.client.chat(self.messages, tools, think, view.on_event)
            parts.append(reply_record(result))
            for attempt in range(1, MAX_CONTINUES + 1):
                if not self.can_continue(result):
                    break
                view.note = f"reply was cut off, continuing ({attempt} of {MAX_CONTINUES})"
                partial = self.recent_part(result.raw or result.content)
                try:
                    more = self.client.chat(
                        [*self.messages, {"role": "assistant", "content": partial}], tools, False, view.on_event
                    )
                except OllamaError as exc:  # keep what was already written
                    self.console.print(Text(f"Could not continue: {exc}", style="yellow"))
                    break
                parts.append(reply_record(more))
                if not more.tool_calls and not (more.raw or more.content).strip():
                    result.truncated = False  # nothing left to add
                    break
                result = join_replies(result, more)
        # Printed once, when complete: the thinking tail, then the text without raw tool-call markup.
        calls, cleaned = parse_tool_calls(result.tool_calls, result.content)
        rescued = not calls and not cleaned and bool(result.thinking.strip()) and not parse_tool_calls([], result.thinking)[0]
        self.keep_record(parts, view, result, rescued)
        if rescued:
            # The answer ended up in the thinking (a stray <think> tag, for example). Shown and kept as the answer,
            # so it is neither lost on screen nor missing from the chat in the next message.
            result.content, result.thinking, cleaned = result.thinking.strip(), "", result.thinking.strip()
        if result.thinking.strip():
            detail, tail = thinking_tail(result.thinking)
            section(self.console, "Thinking", " · ".join(filter(None, [self.config.model_name, detail])))
            self.console.print(Text(tail, style="dim italic"))
        if calls:
            section(self.console, "Steps", self.config.model_name)
        elif cleaned:
            section(self.console, "Response", f"{self.config.model_name} · from the model's thinking" if rescued else self.config.model_name)
            if rescued:
                self.console.print(Text("The model put its answer in its thinking, so the thinking is shown as the answer.", style="yellow"))
            self.clock.mark_answer(view.first_content)
        if cleaned:
            self.console.print(Markdown(cleaned))
        return result

    def keep_record(self, parts: list[dict[str, Any]], view: StreamView, result: ChatResult, rescued: bool) -> None:
        """Keep the last replies as they arrived in .picocoder/, to trace display problems. Never fails the turn."""
        path = self.undo.state_dir / RECORD_FILE
        entry = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": self.config.model_name,
            "order": view.order, "parts": parts, "answer_from_thinking": rescued,
            "final_content": result.content[:RECORD_CHARS], "final_thinking": result.thinking[:RECORD_CHARS],
        }
        try:
            old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            old = old if isinstance(old, list) else []
        except (OSError, ValueError):
            old = []
        try:
            self.undo.ensure_dirs()
            path.write_text(json.dumps([*old, entry][-RECORD_KEEP:], ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass

    def can_continue(self, result: ChatResult) -> bool:
        """Only a cut-off text answer is continued: not a tool request, and not a reply stuck in a loop."""
        if not result.truncated or not result.content.strip() or is_repeating(result.content):
            return False
        return not parse_tool_calls(result.tool_calls, result.content)[0]

    def recent_part(self, text: str) -> str:
        """The end of a partial reply that still leaves room in the context to go on."""
        free = self.config.num_ctx - self.used_tokens() - self.config.max_reply_tokens // 2
        return text[-max(1500, int(free * 3)):]

    def compress(self, keep_last_request: bool) -> str:
        """Summarize the older chat. Returns what happened; the chat is unchanged if it did not work."""
        cut = split_at_last_request(self.messages) if keep_last_request else len(self.messages)
        older = self.messages[1:cut]
        if not worth_compressing(older):
            return "Nothing to compress yet: the chat is still short."
        before = self.used_tokens()
        text = transcript(older, max(2000, (self.config.num_ctx - 1100) * 3))
        with live_view(StreamView(self.console, "compressing the older chat")):
            data = self.client.chat_json(
                self.config.model_name,
                [{"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": text}], SUMMARY_SCHEMA, 600,
            )
        summary = build_summary(data, older)
        if summary is None:
            return "The model gave no usable summary, so the chat is unchanged."
        self.messages = [self.messages[0], *summary, *self.messages[cut:]]
        self.console.print(Text(summary[0]["content"], style="dim"))
        return f"Compressed: {before:,} -> {self.used_tokens():,} tk."

    def compress_if_full(self) -> None:
        """Before old messages would be dropped, keep their content as a summary instead."""
        room = max(1024, self.config.num_ctx - self.schema_tokens)
        older = self.messages[1:split_at_last_request(self.messages)]
        if total_tokens(self.messages) <= int(room * PRUNE_THRESHOLD) or not worth_compressing(older):
            return
        self.console.print("[dim]The context is nearly full, compressing the older chat.[/dim]")
        try:
            self.console.print(Text(self.compress(keep_last_request=True), style="dim"))
        except OllamaError as exc:
            self.console.print(Text(f"Could not compress: {exc}", style="yellow"))

    def run_turn(self, user_text: str, intent: str | None = None, allow_edits: bool = False) -> None:
        """Run one user prompt through the autonomous tool loop. Ctrl+C propagates to the caller.

        `intent` is the user's own wording when user_text also contains piped input.
        """
        self.begin_turn()
        asked = user_text if intent is None else intent
        self.no_files = not allow_edits and forbids_files(asked)
        self.read_only = self.no_files or (not allow_edits and is_question_only(asked))
        try:
            self._run_steps(user_text)
        finally:
            self.end_turn(edits_possible=not self.read_only)

    def _run_steps(self, user_text: str) -> None:
        if self.no_files:
            self.console.print("[dim]You asked for no files: file edits are off for this message.[/dim]")
        elif self.read_only:
            self.console.print("[dim]Question: file edits are off for this message (/edit <message> allows them).[/dim]")
        named = named_files(self.config.workspace_root, user_text)
        note = f"\n\n(picocoder: the files you mean are at {', '.join(f'`{n}`' for n in named)}.)" if named else ""
        self.messages.append({"role": "user", "content": user_text + note})
        self.loop.reset()
        self.stuck_on = ""
        self.tools.bad_commands = 0
        self.tools.timed_out = None
        steps = 0
        broken_calls = 0
        failures: list[str] = []  # the failed tool results in a row, newest last
        self.compress_if_full()
        while True:
            self.messages[0] = self.system_message()
            think = self.config.effective_think
            self.config.ephemeral_think = False  # one-shot escalation is consumed by this call
            pruned, stats = prune_messages(self.messages, max(1024, self.config.num_ctx - self.schema_tokens))
            if stats["compressed"] or stats["evicted"]:
                self.loop.reset()  # results the model saw are gone now, so asking again is no loop
                self.console.print(
                    f"[dim]context pruned: {stats['before']:,} -> {stats['after']:,} tk "
                    f"({stats['compressed']} compressed, {stats['evicted']} groups evicted)[/dim]"
                )
                self.messages = pruned
            if think:
                self.console.print("[dim]thinking enabled for this step[/dim]")
            try:
                result = self.stream_once(think)
            except OllamaError as exc:
                self.console.print(Text(str(exc), style="bold red"))
                if self.messages[-1]["role"] == "user":
                    self.messages.pop()  # no reply came: sending it again must not double it
                return
            calls, cleaned = parse_tool_calls(result.tool_calls, result.content)
            if result.truncated:
                self.console.print(
                    "[yellow]The reply is not complete: the model started repeating itself.[/yellow]" if is_repeating(cleaned)
                    else f"[yellow]The reply is not complete: it was still cut off after {MAX_CONTINUES} continuations. "
                    "Ask for a smaller part.[/yellow]" if cleaned
                    else f"[yellow]Reply stopped at the {self.config.max_reply_tokens:,}-token limit.[/yellow]"
                )
                if not calls and is_repeating(cleaned):
                    cleaned = cleaned[:TRUNCATED_KEEP_CHARS]  # do not fill the context with a runaway reply
            if not calls:
                cleaned = cap_piped(cleaned, max(TRUNCATED_KEEP_CHARS, int(self.config.num_ctx * 1.2)), head_share=0.6)
            assistant: dict[str, Any] = {"role": "assistant", "content": cleaned}
            if calls:
                assistant["tool_calls"] = [c.as_message_call() for c in calls]
            self.messages.append(assistant)
            if not calls:
                if not cleaned and not result.thinking:
                    self.console.print("[dim](empty reply from model)[/dim]")
                return

            pending = list(calls)
            try:
                for call in calls:
                    output = self.execute_call(call)
                    self.messages.append({"role": "tool", "content": output, "tool_name": call.name})
                    pending.pop(0)
                    failed = failed_result(call.name, output)
                    if failed:
                        failures.append(output)
                    elif failed is False:
                        failures.clear()
            finally:
                # Keep assistant(tool_calls) <-> tool pairing intact even when interrupted.
                for call in pending:
                    self.messages.append({"role": "tool", "content": "[cancelled by user]", "tool_name": call.name})

            broken_calls += sum(call.broken for call in calls)
            if broken_calls > 1:
                self.console.print(
                    "[yellow]The model sent a broken request twice, so this turn stopped. "
                    "Ask for something smaller, or try another model.[/yellow]"
                )
                return
            if self.tools.timed_out:
                command, limit = self.tools.timed_out
                self.console.print(Text(
                    f"`{one_command(command)}` ran out of time after {duration(limit)} and was stopped. "
                    "Its work may be half done (for example an incomplete node_modules).\n"
                    "Run it yourself, where you can watch it:", style="yellow"))
                self.console.print(Text(powershell_form(command), style="bold"))
                return
            if self.tools.bad_commands >= 2:
                self.console.print(Text(
                    "The model gave two commands that do not exist, so this turn stopped. "
                    "Write the exact command in your message, or check it with its help.", style="yellow"))
                return
            if self.stuck_on:
                self.console.print(Text(
                    f"The model kept asking for the same thing ({self.stuck_on}), so this turn stopped. "
                    "Name the file or folder in your message and try again.", style="yellow"))
                return
            if len(failures) >= ERROR_STREAK:
                last = next((line for line in failures[-1].splitlines() if line.strip()), "")
                self.console.print(Text(f"The last {len(failures)} steps all failed. Last one:", style="yellow"))
                self.console.print(Text(last[:200], style="red"))
                if not self.safety.confirm_yes_no("[Continue? y/N] "):
                    self.console.print("[yellow]Paused. Send a new message to continue.[/yellow]")
                    return
                failures.clear()
            steps += 1
            if self.config.max_steps and steps >= self.config.max_steps:
                if self.safety.confirm_yes_no(f"[Max steps ({self.config.max_steps}) reached. Continue? y/N] "):
                    steps = 0
                    continue
                self.console.print("[yellow]Paused. Send a new message to continue. /steps changes the limit.[/yellow]")
                return

    def same_paths(self, args: dict[str, Any]) -> dict[str, Any]:
        """`a.md` and `C:/.../project/a.md` are one file for the loop guard."""
        fixed = dict(args)
        for key in ("path", "directory"):
            if isinstance(fixed.get(key), str):
                fixed[key] = str(resolve_path(fixed[key], self.config.workspace_root)).lower()
        return fixed

    def execute_call(self, call: ToolCall) -> str:
        label = tool_result_summary(call.name, call.arguments)
        self.console.print(Text(f"> {label}", style="bold cyan"))
        if call.error:
            output = call.error
        elif self.read_only and call.name in WRITE_TOOLS:
            output = NO_FILES_MESSAGE if self.no_files else EDITS_OFF_MESSAGE
        elif self.loop.check(call.name, self.same_paths(call.arguments)):
            output = LoopDetector.MESSAGE
            path = str(call.arguments.get("path", ""))
            if call.name in {"read_file", "edit_file"} and path and not resolve_path(path, self.config.workspace_root).exists():
                hits = same_name(self.config.workspace_root, path)
                output += f" That file does not exist. Did you mean `{hits[0]}`?" if len(hits) == 1 else ""
            if self.loop.stuck:
                self.stuck_on = label
        else:
            before = self.tools.modification_count
            output = self.tools.execute(call.name, call.arguments)
            if self.tools.modification_count != before:
                self.loop.reset()
                self.note_change(call.arguments.get("path", ""))
            if call.name == "run_shell" and output.startswith("Exit code:"):
                self.shell_ran = True
        preview = output.splitlines()
        shown = "\n".join(preview[:RESULT_PREVIEW_LINES])
        if len(preview) > RESULT_PREVIEW_LINES:
            shown += f"\n... ({len(preview) - RESULT_PREVIEW_LINES} more lines sent to the model)"
        style = "red" if output.startswith("ERROR") else "dim"
        self.console.print(Text(shown, style=style))
        return output

    def run_turn_safe(self, user_text: str, intent: str | None = None, allow_edits: bool = False) -> None:
        try:
            self.run_turn(user_text, intent, allow_edits)
        except KeyboardInterrupt:
            if self.messages[-1].get("role") == "user":
                self.messages.pop()  # nothing was answered: the next message must not bring it back
            self.console.print("\n[yellow]Interrupted: turn cancelled.[/yellow]")

    def submit(self, user_text: str, intent: str | None = None) -> bool:
        """Handle a plain message: a skill if it asks for one, otherwise a normal turn."""
        asked = user_text if intent is None else intent
        skill = None if forbids_files(asked) else find_skill(asked)  # skills write files; their slash commands still work
        if skill is not None and skill.applies(self):
            return self.run_skill(skill, user_text)
        try:
            self.use_job(job_for(asked))
            checked = self.check_plan_request(user_text) if wants_plan(asked) else user_text
        except KeyboardInterrupt:
            self.console.print("\n[yellow]Cancelled.[/yellow]")
            return True
        self.run_turn_safe(checked, asked)
        return True

    def run_skill(self, skill: Skill, text: str) -> bool:
        if skill.name == "plan" and text:
            try:
                text = self.check_plan_request(text)
            except KeyboardInterrupt:
                self.console.print("\n[yellow]Cancelled.[/yellow]")
                return True
        self.begin_turn()
        try:
            return skill.run(self, text)
        except KeyboardInterrupt:
            self.console.print("\n[yellow]Cancelled.[/yellow]")
            return True
        finally:
            self.end_turn()

    # -- slash commands -------------------------------------------------------------------
    def handle_command(self, line: str) -> bool:
        """Handle a slash command. Returns False when the REPL should exit."""
        parts = line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        c = self.console
        if cmd in {"/exit", "/quit"}:
            return False
        if cmd == "/help":
            table = Table(title=f"picocoder {__version__}", show_header=False, box=None)
            for name, desc in HELP_ROWS:
                table.add_row(Text(name, style="bold"), desc)
            c.print(table)
            c.print("[dim]Ctrl+C cancels the current turn or command. Ctrl+D / Ctrl+Z+Enter exits. "
                    "Pipe input: python app.py 2>&1 | picocoder \"fix this\"[/dim]")
        elif cmd == "/map":
            target = resolve_path(arg or ".", self.config.workspace_root)
            outline = get_repo_outline(target, max_tokens=400, workspace_root=self.config.workspace_root)
            c.print(Panel(outline, title=f"repo outline: {rel_display(target, self.config.workspace_root)}", border_style="cyan"))
            if not outline.startswith(("ERROR", "(no ")) and self.safety.confirm_yes_no(
                "Pin this outline into the system prompt? y/N "
            ):
                self.pinned = outline
                self.messages[0] = self.system_message()
                c.print(f"[green]Pinned (~{estimate_tokens(outline)} tk). /clear removes it.[/green]")
        elif cmd == "/think":
            self.config.think_mode = not self.config.think_mode
            self.config.ephemeral_think = False
            c.print(f"Thinking: [bold]{'ON' if self.config.think_mode else 'OFF'}[/bold]")
        elif cmd == "/model":
            self.choose_models(arg)
        elif cmd == "/ctx":
            try:
                requested = int(arg)
            except ValueError:
                c.print(Text(f"Usage: /ctx <int>   (current {self.config.num_ctx:,}; it is saved for all projects)"))
                return True
            value = clamp_ctx(requested)
            self.config.num_ctx = value
            msg = f"num_ctx = {value:,}"
            if value != requested:
                msg += f" (clamped from {requested})"
            warning = save_ctx(self.config.settings_file, value) if self.config.settings_file is not None else ""
            if self.config.settings_file is None:
                msg += " (this session only)"
            elif not warning:
                msg += " (saved for all projects)"
            c.print(Text(msg, style="green"))
            if warning:
                c.print(Text(warning, style="yellow"))
            if value > RECOMMENDED_MAX_CTX:
                c.print(Text(ctx_note(value), style="yellow"))
        elif cmd == "/steps":
            self.choose_steps(arg)
        elif cmd == "/edit":
            if not arg:
                c.print("Usage: /edit <message>   (sends it with file edits allowed)")
                return True
            self.use_job("code")
            self.run_turn_safe(arg, allow_edits=True)
        elif cmd == "/compress":
            try:
                c.print(Text(self.compress(keep_last_request=False), style="green"))
            except OllamaError as exc:
                c.print(Text(str(exc), style="red"))
        elif cmd == "/undo":
            message = self.undo.undo()
            if self.undo.last_undone is not None:
                self.tools.read_files_history.discard(self.undo.last_undone)
                self.undo.last_undone = None
            self.loop.reset()
            c.print(message)
        elif cmd == "/context":
            self.print_context()
        elif cmd == "/clear":
            self.reset_conversation()
            c.print("[green]Conversation cleared (rules file kept; the old chat stays saved for /resume).[/green]")
        elif cmd == "/resume":
            self.choose_session()
        elif cmd == "/auto":
            self.set_auto(arg.strip().lower())
        elif (skill := skill_for_command(cmd)) is not None:
            self.run_skill(skill, arg)
        else:
            c.print(f"Unknown command {cmd}. Type /help.")
        return True

    def print_context(self) -> None:
        by_role: dict[str, int] = {}
        counts: dict[str, int] = {}
        for m in self.messages:
            role = m.get("role", "?")
            by_role[role] = by_role.get(role, 0) + message_tokens(m)
            counts[role] = counts.get(role, 0) + 1
        table = Table(title="Context usage")
        table.add_column("Part")
        table.add_column("Messages", justify="right")
        table.add_column("Tokens (est.)", justify="right")
        for role in ("system", "user", "assistant", "tool"):
            if role in by_role:
                table.add_row(role, str(counts[role]), f"{by_role[role]:,}")
        table.add_row("tool schemas", "-", f"{self.schema_tokens:,}")
        used = self.used_tokens()
        table.add_row("[bold]total[/bold]", str(len(self.messages)), f"[bold]{used:,} / {self.config.num_ctx:,}[/bold]")
        self.console.print(table)
        self.console.print(f"Prune threshold: {int(self.config.num_ctx * 0.75):,} tk (75%). Undo depth: {len(self.undo)}.")
        files = sorted(rel_display(p, self.config.workspace_root) for p in self.tools.read_files_history)
        self.console.print(Text("Files read: " + (", ".join(files) if files else "(none)")))
        if self.config.rules_source:
            self.console.print(f"Rules: {self.config.rules_source} ({len(self.config.rules_text)} chars)")
        if self.pinned:
            self.console.print(f"Pinned outline: ~{estimate_tokens(self.pinned)} tk")


# -- stdin / console helpers ------------------------------------------------------------------

def cap_piped(text: str, limit: int = PIPE_MAX_CHARS, head_share: float = 0.2) -> str:
    """Keep the head and (mostly) the tail: tracebacks put the useful part last."""
    text = text.strip("\n")
    if len(text) <= limit:
        return text
    marker = "\n...[shortened]...\n"
    head = int(limit * head_share)
    tail = limit - head - len(marker)
    return text[:head] + marker + text[-tail:]


def reattach_console_stdin() -> bool:
    """After reading a pipe to EOF, reopen the real console so y/n prompts still work."""
    name = "CONIN$" if sys.platform.startswith("win") else "/dev/tty"
    try:
        sys.stdin = open(name, "r", encoding="utf-8", errors="replace")
        return True
    except OSError:
        return False


def build_one_shot_task(task: str, piped: str | None) -> str:
    if piped is None:
        return task
    if not task:
        task = "Analyze this input and fix the problem it shows."
    return f"{task}\n\nPiped input:\n```\n{piped}\n```"


def make_prompt_reader(console: Console) -> Callable[[str], str]:
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import InMemoryHistory

        from picocoder.completion import SlashCompleter

        session: Any = PromptSession(history=InMemoryHistory(), completer=SlashCompleter(HELP_ROWS), complete_while_typing=True)

        def read(prompt: str) -> str:
            return session.prompt(prompt)

        return read
    except Exception:  # no real console (e.g. some IDE terminals): fall back to plain input
        return lambda prompt: console.input(prompt, markup=False)


def repl(app: App) -> int:
    console = app.console
    read = make_prompt_reader(console)
    console.print("[dim]Type /help for commands. Ctrl+C cancels a turn.[/dim]")
    while True:
        try:
            if not repl_step(app, read):
                console.print("Bye.")
                return 0
        except KeyboardInterrupt:  # also while the status line is drawn or just after a cancelled turn
            continue


def repl_step(app: App, read: Callable[[str], str]) -> bool:
    """One prompt and its answer. Returns False when the user leaves."""
    console = app.console
    console.print()
    console.print(Text(app.status(), style="bold red" if app.config.auto_approve_shell else "dim"))
    section(console, "You")
    try:
        line = read("picocoder> ").strip()
    except EOFError:
        return False
    if not line:
        return True
    try:
        if not line.startswith("/"):
            app.submit(line)
            return True
        try:
            return app.handle_command(line)
        except KeyboardInterrupt:
            console.print("\n[yellow]Cancelled.[/yellow]")
            return True
    finally:
        app.save_session()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cli(argv)
    console = Console()

    piped: str | None = None
    if sys.stdin is not None and not sys.stdin.isatty():
        try:
            data = sys.stdin.read()
        except (OSError, UnicodeDecodeError):
            data = ""
        if data.strip():
            piped = cap_piped(data)
        reattach_console_stdin()

    config, warnings = load_config(args, settings_file=SETTINGS_FILE)
    for w in warnings:
        console.print(f"[yellow]{w}[/yellow]")

    client = OllamaClient(config)
    task = " ".join(args.task).strip()
    one_shot = bool(task) or piped is not None

    console.print(
        f"[bold green]picocoder {__version__}[/bold green] [dim]| workspace: {config.workspace_root} | "
        f"model: {config.model_name} | ctx: {config.num_ctx}[/dim]"
    )
    if config.rules_source:
        console.print(f"[dim]Loaded project rules from {config.rules_source}.[/dim]")
    if config.auto_approve_shell:
        console.print("[bold red]WARNING: Auto ALL is on. Every edit and command runs without asking, deletes and git push too. "
                      "Type /auto on or /auto off to change it.[/bold red]")

    try:
        health = client.check_health()
    except KeyboardInterrupt:
        console.print("[yellow]Cancelled.[/yellow]")
        return 130
    if not health.reachable:
        console.print(f"[bold red]{health.message}[/bold red]")
        return 1
    if not health.model_available:
        console.print(f"[bold yellow]{health.message}[/bold yellow]")
        if one_shot:
            return 1
        console.print("[dim]You can still switch with /model <name>.[/dim]")

    interactive = sys.stdin is not None and sys.stdin.isatty()
    app = App(config, client, console, interactive=interactive)
    try:
        if args.resume and not interactive:
            console.print("[yellow]--resume needs a terminal to pick a session; use --continue for the newest one.[/yellow]")
        elif args.resume:
            app.choose_session()
        elif args.continue_session:
            app.resume_newest()
        if one_shot:
            section(console, "You")
            console.print(Text(task or "(piped input)"))
            try:
                return 0 if app.submit(build_one_shot_task(task, piped), intent=task) else 1
            finally:
                app.save_session()
        return repl(app)
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
