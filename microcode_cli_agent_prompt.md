## SYSTEM / BUILDER PROMPT FOR CLAUDE CODE

You are a Principal Systems & AI Tooling Engineer working inside an agentic CLI environment with direct filesystem and shell access. Build a complete, production-quality, lightweight CLI coding agent named **`microcode`**, engineered specifically to run on **Windows**, written in **Python 3.11+**, designed for **general/language-agnostic coding and scripting**, and optimized for constrained hardware (**8GB system RAM + 2GB AMD GPU via Vulkan**) running **`qwen3:4b`** (with seamless fallback support for `qwen2.5-coder:3b`) served locally by **Ollama**.

### 0. Execution Workflow (Claude Code Phased Build)

Do NOT attempt to dump the entire repository without testing. Execute this build cleanly in 4 phases:

1. **Phase 1 (Foundation):** Create `pyproject.toml`, `microcode/__init__.py`, `microcode/config.py`, and `microcode/prompts.py`. Set up the virtual environment or verify imports.

2. **Phase 2 (Deterministic Core):** Build `microcode/safety.py`, `microcode/context_manager.py`, and `microcode/tools.py`.

3. **Phase 3 (LLM & REPL):** Build `microcode/llm.py` and `microcode/main.py`.

4. **Phase 4 (Verification & Docs):** Build the full offline `tests/` suite (`pytest`), run `pytest -q`, fix all edge cases until 100% green, verify CLI `--help` startup, and write `README.md`.

### 1. Core Design Philosophy & Hardware Constraints

Small local models (`3B–4B` parameters) running on partial CPU/Vulkan offload fail when given bloated system prompts, 20+ tools, massive file dumps, or strict diff line-number math. **The Python harness must do the heavy lifting in deterministic code**, keeping the LLM's job narrow, structured, and fast:

1. **Zero Heavy Frameworks:** Do NOT use LangChain, LlamaIndex, or CrewAI. Runtime dependencies MUST be strictly limited to `httpx`, `rich`, `prompt-toolkit`, and `pydantic` (`pytest` and `respx` or `unittest.mock` for dev/test) to keep Python's baseline RAM footprint under \~60MB.

2. **Hardware-Safe Context Budget (`num_ctx = 4096` default, configurable up to `6144`):**

   * On an untested 8GB RAM + 2GB VRAM system, `qwen3:4b` (\~2.6GB weights) already spills partially into system RAM. Default `NUM_CTX` to **`4096`** (overridable via `--ctx 6144` or `MICROCODE_NUM_CTX`) so Windows never thrashes the pagefile/swap on cold boot.

   * Always pass `"options": {"num_ctx": config.num_ctx, "temperature": 0.2}` and `"keep_alive": "10m"` in Ollama `/api/chat` payloads.

3. **Ephemeral Auto-Think Control (Dual Ollama Protocol Support):**

   * Default `think_mode` to `False` for fast routine file reads and edits.

   * **One-Shot Ephemeral Escalation:** If `edit_file` fails matching or `run_shell` returns a non-zero exit code, automatically enable thinking for **one single recovery turn** (`ephemeral_think = True`), then immediately revert to `think_mode` (`False`) on the next turn so CPU/Vulkan inference doesn't burn 800 thinking tokens on every subsequent step. Users can also manually toggle persistent thinking via `/think`.

   * **Dual Protocol Handling:** Newer Ollama releases accept top-level `"think": bool` on `/api/chat` and stream reasoning inside `chunk["message"]["thinking"]`, whereas older Ollama releases or raw templates stream `<think>...</think>` inside `chunk["message"]["content"]` and rely on `/no_think` in the prompt. Support **both** seamlessly (if Ollama returns HTTP 400 on `"think"`, retry automatically without the `"think"` field and rely on `/no_think` tag injection; parse both `message.thinking` and `<think>...</think>` tags into a dimmed `Rich` panel).

4. **Search-and-Replace Over Unified Diffs:** Small models fail at line-number arithmetic in unified diffs and truncate full-file rewrites. All file modifications MUST use exact/fuzzy `search_block` -> `replace_block` matching.

5. **Windows-First Reliability:**

   * Open/write all text files with `encoding="utf-8", errors="replace"`. Preserve original file line endings (`\r\n` vs `\n`) when writing edits so Git diffs stay clean on Windows, while normalizing `\r\n` -> `\n` in memory during `search_block` matching.

   * Normalize all paths via `pathlib.Path.resolve()` so forward slashes (`/`) emitted by the LLM work seamlessly on Windows.

   * Run shell commands via `powershell.exe -NoProfile -NonInteractive -Command ...` (with automatic fallback to `cmd.exe` or `/bin/sh` if cross-platform tested), forcing UTF-8 output (`[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; ...`) to prevent Windows `cp1252` `UnicodeDecodeError` crashes.

   * **Graceful `Ctrl+C` Interrupts:** Pressing `Ctrl+C` while the LLM is streaming or while a subprocess is executing MUST cancel *only* the active turn/process and return cleanly to the `microcode>` prompt without crashing the REPL.

6. **Language-Agnostic File & Symbol Discovery:** Do not use compiled C-extensions like `tree-sitter`. Use pure-Python regex/heuristic structural outlines (`def `, `async def `, `class `, `function `, `func `, `struct `, `interface `, `type `, `const `, `export `, `#` headers) across any scripting or compiled language.

### 2. Tech Stack & Project Structure

Use **Python 3.11+** with the following modular layout:

```
microcode/
├── pyproject.toml           # Runtime: httpx, rich, prompt-toolkit, pydantic | Dev: pytest
├── README.md                # Windows + Ollama AMD Vulkan setup, tuning & usage guide
├── microcode/
│   ├── __init__.py
│   ├── main.py              # CLI entrypoint, stdin pipe support, REPL loop, slash commands
│   ├── config.py            # Settings, CLI/env overrides, .microcoderules / AGENT.md loader
│   ├── llm.py               # Ollama streaming client, dual <think> handler, tool-call normalizer, loop guard
│   ├── context_manager.py   # Token estimator, template-safe pruning, language-agnostic repo_outline
│   ├── tools.py             # The 7 core tools, CRLF-preserving fuzzy matcher, read-history state sync
│   ├── safety.py            # Workspace path sandbox, colorized diffs, [y/n/a] prompts, multi-step undo stack
│   └── prompts.py           # Ultra-compact (<450 tokens) Windows-aware system prompt
└── tests/
    ├── test_tools_matching.py   # Exact, CRLF, trailing-space, dedent/re-indent, and ambiguity tests
    ├── test_llm_parsing.py      # <think>, message.thinking, XML <tool_call>, JSON fallback, alias mapping, loop guard
    ├── test_context_pruning.py  # Sliding-window pruning preserving assistant(tool_calls)->tool pairing
    └── test_safety_undo.py      # Path sandboxing & multi-step undo for both edited and newly created files

```

### 3. Detailed Module Specifications

#### A. `microcode/config.py`

* Configurable via CLI arguments and environment variables (`MICROCODE_*`):

  * `ollama_base_url`: default `http://localhost:11434`

  * `model_name`: default `qwen3:4b`

  * `num_ctx`: default `4096` (CLI flag `--ctx`, recommended range `4096`–`6144`)

  * `max_read_lines`: default `200` (hard cap per `read_file` call)

  * `max_steps`: default `12` (maximum consecutive autonomous tool-call turns per user prompt before pausing to ask `[Max steps (12) reached. Continue? y/N]`)

  * `think_mode`: default `False` (persistent toggle), plus runtime `ephemeral_think: bool = False`

  * `auto_approve_edits`: default `False` (toggled via `/auto` or `--auto-edit`)

  * `auto_approve_shell`: default `False` (ONLY enabled if explicit `--dangerously-auto-shell` CLI flag is passed; `/auto` NEVER auto-approves shell commands)

  * `workspace_root`: `Path.cwd().resolve()`

* On startup, check for `.microcoderules` or `AGENT.md` in `workspace_root`; if found, load and truncate cleanly to 1,000 characters for injection into the system prompt.

#### B. `microcode/prompts.py` (Strict <450 Token Budget)

Write a crisp, high-signal system prompt tailored for `qwen3:4b`:

1. Explicitly state host environment: `OS: Windows (use PowerShell syntax in run_shell; never use Linux-only commands like rm -rf, grep, cat, touch, head, tail)`.

2. Workflow rules:

   * Inspect directory layout (`list_files`, `repo_outline`, or `search_code`) before guessing file paths.

   * Always call `read_file` on target lines before `edit_file`.

   * In `edit_file`, keep `search_block` focused (3–15 lines) with exact surrounding lines so it matches uniquely.

   * Never tell the user to edit files manually—apply changes directly with `edit_file` or `create_file`.

   * Verify non-trivial script/code changes via `run_shell` when appropriate.

3. Inject `.microcoderules` / `AGENT.md` if present.

4. Append `/no_think` when effective thinking (`think_mode or ephemeral_think`) is `False`.

#### C. `microcode/safety.py` (Workspace Sandboxing & Multi-Step Undo Stack)

* **Workspace Sandbox Guard:** Resolve all target paths for `edit_file` and `create_file`. If a resolved path falls outside `config.workspace_root`, block by default unless the user explicitly confirms an elevated `[OUTSIDE WORKSPACE WARNING: Allow write to <path>? y/N]` prompt (never bypassed by `/auto`).

* **Diff & Preview UI:** Generate clean colorized unified diffs using `difflib.unified_diff` rendered inside a `Rich` panel before writing files. Support confirmation responses: `[y]`es, `[n]`o, `[a]`lways (enables `auto_approve_edits` for the session).

* **Multi-Step Session Undo Stack (`UndoManager`):**

  * Maintain an ordered in-memory stack + disk backups in `.microcode/backups/` (ensure `.microcode/` is auto-ignored or has a `.microcode/.gitignore` with `*`).

  * Record two action types:

    1. ` modified`: snapshot exact original bytes before `edit_file` or overwrite in `create_file`. `/undo` restores exact original bytes.

    2. `created`: record newly created file path when it did not previously exist. `/undo` deletes the newly created file cleanly.

  * Support repeated `/undo` calls stepping backward through the entire session history.

#### D. `microcode/tools.py` (7 Focused Tools with Compact JSON Schemas)

Keep tool descriptions and parameter schemas concise so tool definitions consume minimal tokens:

1. `list_files(directory: str = ".", max_depth: int = 3)`

   * Compact relative forward-slash tree, ignoring `.git`, `node_modules`, `__pycache__`, `.venv`, `venv`, `.microcode`, `dist`, `build`, `.vs`, `bin`, `obj`, `.pytest_cache`. Caps output at 150 entries with a truncation note if exceeded.

2. `repo_outline(path: str = ".")`

   * Calls `context_manager.get_repo_outline(path)` on demand to return a compact (\~400-token max) structural symbol map (classes, functions, script entrypoints, headers) across files in `path` without loading full file contents.

3. `search_code(query: str, path: str = ".")`

   * Uses `rg` (`ripgrep`) if detected via `shutil.which("rg")`, falling back cleanly to pure-Python `os.walk` + case-insensitive regex ( falling back to literal substring search if `query` is not valid regex), skipping binary files (`\x00` check in first 4KB). Caps output at 30 matches (`file:line: snippet`).

4. `read_file(path: str, start_line: int = 1, end_line: int = 160)`

   * Clamps range to `config.max_read_lines`. Prefixes lines with `L{num}: ` and includes a footer `--- Showing lines X-Y of Z ---`.

   * Adds `resolved_path` to `read_files_history: set[Path]`.

5. `edit_file(path: str, search_block: str, replace_block: str)`

   * **Read-before-edit guard:** Reject if `resolved_path` is not in `read_files_history`, telling the model to call `read_file` first.

   * **CRLF Preservation & 3-Tier Fuzzy Matcher:**

     * Detect whether the original file uses `\r\n` or `\n`. Convert both file content and `search_block`/`replace_block` to `\n` for matching, then restore the file's original line-ending style when writing!

     * *Tier 1:* Exact match.

     * *Tier 2:* Line-by-line match stripping trailing whitespace on each line.

     * *Tier 3:* Indentation-flexible match (`textwrap.dedent` comparison of non-empty lines, automatically re-indenting `replace_block` to match the matched block's baseline indentation).

     * **Uniqueness Check:** At whichever tier succeeds first, if **0 matches** are found, set `config.ephemeral_think = True` and return a helpful diagnostic (e.g., closest matching line numbers or reminder to `read_file`). If **>1 matches** are found, reject and ask for 2–4 more lines of surrounding context.

   * **Post-Edit Snippet & State Sync:** After approval, backup, and write, keep `resolved_path` in `read_files_history` and return a confirmation message **plus** a 10-line `L{num}: ` snippet around the newly edited region so the model immediately knows updated line numbers without needing another `read_file` turn.

6. `create_file(path: str, content: str)`

   * Sandbox check -> preview in `Rich` syntax panel -> user approval -> backup if overwriting existing file (or register `created` on undo stack) -> write UTF-8.

   * **State Sync:** Automatically add `resolved_path` to `read_files_history` so subsequent `edit_file` calls on a newly created file succeed immediately!

7. `run_shell(command: str)`

   * Show command in a high-visibility warning panel. Require explicit `[y/N]` confirmation unless `--dangerously-auto-shell` was passed at CLI startup.

   * Execute via PowerShell on Windows (`["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", f"[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; {command}"]`) with `timeout=60`, `encoding="utf-8"`, `errors="replace"`.

   * Capture combined `stdout` + `stderr` + exit code. Truncate output smartly if >2,200 chars (keep first 600 chars + `\n...[truncated]...\n` + last 1,600 chars so both command header errors and final stack trace lines survive).

   * If exit code != 0, trigger `config.ephemeral_think = True` for the next LLM turn.

#### E. `microcode/llm.py` (Small-Model Resilience Layer)

* Use `httpx` streaming (`POST /api/chat`, `stream: True`, `timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)`).

* **Startup & Pre-Flight Check:** Helper `check_ollama_health()` verifying Ollama is reachable at `ollama_base_url` (`/api/tags`) and checking whether `model_name` is pulled; if missing, print the exact command (`ollama pull qwen3:4b`) cleanly without an ugly Python traceback.

* **Dual Thinking Stream Parser:**

  * Handle streaming `message.thinking` chunks AND in-band `<think>...</think>` state-machine parsing across token boundaries so thinking text renders smoothly in dim style without leaking `<think>` tags into final content or breaking tool parsing.

* **Multi-Format Tool-Call Normalizer:**

  * Primary: parse native Ollama `message.tool_calls`.

  * Fallback 1 (Qwen3 native XML fallback): extract `<tool_call>\s*(\{.*?\})\s*</tool_call>` blocks from `message.content` if `tool_calls` is empty.

  * Fallback 2 (Markdown JSON fallback): extract fenced `json { "name": ..., "arguments": ... } ` blocks if the entire assistant response is a tool invocation.

  * **Argument Alias Adapter:** Map common small-model hallucinations to canonical parameter names before execution:

    * `file_path`, `filepath`, `filename`, `target_file`, `dir` -> `path` (or `directory` for `list_files`)

    * `old_str`, `old_text`, `search`, `find`, `original` -> `search_block`

    * `new_str`, `new_text`, `replace`, `replacement` -> `replace_block`

    * `cmd`, `powershell`, `script` -> `command`

    * `pattern`, `regex`, `term` -> `query`

    * Coerce stringified integers (`"1"`, `"150"`) to `int` for `start_line`, `end_line`, `max_depth`.

* **Loop Detector:**

  * Track `(tool_name, canonical_json_args)` hashes across the last 6 tool calls in the current user turn. If the exact same call is attempted a second time (without an intervening file modification), block execution and return a synthetic tool result: `"ERROR: Loop detected — you already called this exact tool with identical arguments. Review previous results and choose a different action."`

#### F. `microcode/context_manager.py` (Template-Safe Pruning & Outlines)

* Token estimator: `max(1, int(len(text) / 3.5))` across message content + serialized `tool_calls`.

* Status bar formatter: `[Model: qwen3:4b | Think: OFF ( or AUTO-1) | Context: 1,840 / 4,096 tk | Auto-Edit: OFF]`.

* `get_repo_outline(root_path, max_tokens=400)`:

  * Walks non-ignored text/code files (`.py`, `.js`, `.ts`, `.tsx`, `.ps1`, `.sh`, `.bat`, `.go`, `.rs`, `.c`, `.cpp`, `.h`, `.cs`, `.java`, `.rb`, `.php`, `.md`, `.toml`, `.yaml`, `.json`), extracting top-level class/function/header signatures with line numbers (`L12: def parse_args(...)`), capped strictly at `max_tokens`.

* **Chat-Template-Safe Sliding-Window Pruning:**

  * Trigger when estimated context exceeds **75% of `num_ctx`** (\~3,072 tokens at 4K, \~4,608 at 6K).

  * **CRITICAL INVARIANT:** Never delete an `assistant` message containing `tool_calls` while leaving orphaned `tool` messages, or delete `tool` messages completely while leaving an unmatched `tool_calls` array—doing so breaks Qwen3's Jinja chat template in Ollama!

  * Instead:

    1. Always keep `messages[0]` (System Prompt) and `messages[1]` (Initial/Pinned User Goal) intact.

    2. Keep the most recent 6 messages completely untouched.

    3. Phase 1 compression: Replace verbose `content` inside older `role == "tool"` messages with compact 1-line placeholders (`"[Pruned earlier read_file('app.py') output (140 lines) to free context]"`), and strip `<think>` blocks from older assistant turns.

    4. Phase 2 eviction (if still >75%): Drop complete oldest turn groups atomically (`user` turn or `assistant(tool_calls)` + all its corresponding `tool` result messages together as an indivisible unit).

#### G. `microcode/main.py` (CLI Modes, Stdin Piping & Interactive REPL)

Build an ergonomic Windows-ready CLI using `argparse`, `prompt_toolkit`, and `rich`:

* **Three Invocation Modes:**

  1. Interactive REPL: `microcode`

  2. One-shot task: `microcode "add error handling to backup.ps1"`

  3. **PowerShell / Stdin Pipe Mode:** Detect `not sys.stdin.isatty()`! If piped input exists (e.g., `python app.py 2>&1 | microcode "fix this traceback"`), read and cap piped `stdin` (up to 3,000 chars), attach it cleanly to the user prompt, and if interactive confirmation is later required on Windows after `stdin` EOF, open `CONIN$` / handle `prompt_toolkit` console input gracefully (or run one-shot cleanly without crashing on `EOFError`).

* **Slash Commands in REPL:**

  * `/help` — Display commands and keyboard shortcuts.

  * `/map [path]` — Print `repo_outline` directly to the terminal without spending LLM tokens (and optionally offer to pin or inspect).

  * `/think` — Toggle persistent `qwen3:4b` thinking mode ON/OFF.

  * `/model <name>` — Hot-swap Ollama models mid-session (e.g., `/model qwen2.5-coder:3b`), verifying availability via `/api/tags`.

  * `/ctx <int>` — Adjust `num_ctx` live (e.g., `/ctx 6144` or `/ctx 4096`).

  * `/undo` — Pop and restore the most recent file edit or creation from `UndoManager` (supports multiple consecutive `/undo` calls).

  * `/context` — Display token usage breakdown, message count, and `read_files_history`.

  * `/clear` — Reset conversation history, loop hashes, and `read_files_history` while preserving `.microcoderules`.

  * `/auto` — Toggle `auto_approve_edits` (explicitly remind user that `run_shell` still requires confirmation).

  * `/exit` or `/quit` — Exit cleanly.

### 4. Automated Unit Test Suite (`tests/`) — Mandatory Deliverable

Write comprehensive offline unit tests using `pytest` (no live Ollama server required) and **execute `pytest` to verify 100% pass rate before completing the task**:

1. `tests/test_tools_matching.py`:

   * Test `read_file` -> `edit_file` guard enforcement.

   * Test `create_file` automatically registering in `read_files_history` so immediate `edit_file` succeeds.

   * Test Windows `\r\n` preservation (editing a CRLF file keeps CRLF line endings intact, and LF files keep LF).

   * Test Tier 2 (trailing whitespace mismatch) and Tier 3 (indentation mismatch / re-indentation) fuzzy matching, plus ambiguous multi-match rejection.

2. `tests/test_llm_parsing.py`:

   * Test streaming `<think>...</think>` split across tiny chunks AND `message.thinking` field extraction.

   * Test native `tool_calls`, Qwen3 `<tool_call>{...}</tool_call>` XML fallback, and parameter alias normalization (`file_path` -> `path`, `old_str` -> `search_block`, string `"25"` -> `int 25`).

   * Test duplicate tool-call loop detection blocking repeated identical calls.

3. `tests/test_context_pruning.py`:

   * Verify sliding-window pruning brings over-budget conversations under 75% `num_ctx` while strictly preserving `messages[0]`, `messages[1]`, and `assistant(tool_calls)` <-> `tool` pairing integrity.

4. `tests/test_safety_undo.py`:

   * Verify workspace path sandboxing blocks `../outside.txt` unless explicitly approved.

   * Verify multi-step `/undo` accurately deletes a newly created file on first `/undo` and restores a previously edited file's exact bytes on second `/undo`.

### 5. Documentation Deliverable (`README.md`)

Generate a clear, practical `README.md` covering:

1. **Windows Installation (PowerShell):**

   ```
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   pytest
   
   ```

2. **Ollama Model & Hardware Tuning (8GB RAM + 2GB AMD Vulkan):**

   * Commands to pull primary and ultra-light fallback models:

     ```
     ollama pull qwen3:4b
     ollama pull qwen2.5-coder:3b
     
     ```

   * Recommended Windows environment variables for 8GB RAM + 2GB AMD GPU via Vulkan (explaining *why* each matters, and noting to restart Ollama after setting them):

     ```
     setx OLLAMA_VULKAN "1"
     setx OLLAMA_FLASH_ATTENTION "1"
     setx OLLAMA_KV_CACHE_TYPE "q8_0"
     setx OLLAMA_MAX_LOADED_MODELS "1"
     setx OLLAMA_NUM_PARALLEL "1"
     
     ```

   * Practical troubleshooting table: when to stick with default `--ctx 4096` vs scaling up to `--ctx 6144`, and when to switch `/model qwen2.5-coder:3b` if Windows background apps eat available RAM.

3. **Usage Examples:** Interactive REPL, one-shot tasks, PowerShell error piping (`python broken.py 2>&1 | microcode "fix this"`), slash commands, and a starter `.microcoderules` template.

Generate every module, test file, configuration file, and README completely with zero placeholders, `TODO`s, or omitted functions.