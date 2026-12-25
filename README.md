# picocoder

A lightweight, Windows-first CLI coding agent for **small local models** (default `qwen3.5:4b`, faster alternative `qwen2.5-coder:3b`) served by **Ollama**. Built for modest laptops and tested on a Ryzen 7 7730U with integrated graphics, **running on the CPU**.

The Python harness does the heavy lifting in deterministic code, so the model's job stays small:

- **7 focused tools** with compact schemas: `list_files`, `repo_outline`, `search_code`, `read_file`, `edit_file`, `create_file`, `run_shell`.
- **Search-and-replace editing**, not unified diffs. The matcher tries three tiers: exact, then ignoring trailing whitespace, then ignoring indentation (with re-indent). It keeps your file's line endings (CRLF or LF) and its UTF-8 BOM.
- **Safety:** you approve each edit after seeing a diff (`[y]es / [n]o / [a]lways`). Writes outside the workspace need their own approval. Shell commands need a `y/N`, unless you choose an auto mode (see [Auto modes](#auto-modes)). A multi-step `/undo` covers both edits and new files.
- **Small-model resilience:**
  - Tool calls are read from three formats: native `tool_calls`, Qwen `<tool_call>` XML, and a reply made only of JSON calls. If a JSON-only reply contains several calls, only the first one runs, because the later ones are guesses made before seeing any result.
  - Argument aliases (`file_path`, `old_str`, `cmd`, ...) are mapped to the real names.
  - A loop guard blocks a repeated identical call (also the same file written another way). After the second repeat in a row, the turn stops and tells you what the model was stuck on. After the context was pruned, asking again is allowed.
  - A wrong path gets a hint: "Did you mean `how-to-work-with-me.md`?" when a file with that name exists elsewhere in the project. When your message names a project file, also loosely ("the how to work with me"), the model gets its exact path.
  - `a && b` and `a || b` are rewritten for Windows PowerShell 5.1, which does not know them.
  - The read-before-edit rule is enforced.
  - When a message only asks a question, the edit tools are switched off (see [Questions never change files](#questions-never-change-files)).
  - A file request that is cut off or malformed is never run, shown as an answer or kept in the history. The model gets one retry, then the turn stops.
  - Each reply is capped at half the context (2,048 tokens by default). A longer answer is continued up to 3 times and joined; a model that repeats itself is stopped.
- **Thinking is requested only when needed.** It is off by default and turns on for **one** recovery step after a failed edit or shell command (`Think: AUTO-1`). This only affects models that support it: `qwen2.5-coder:3b` has no thinking mode, and `qwen3:4b` kept reasoning in our test even with it off.
- **Interview skill:** asks you about a project one question at a time, then writes `AGENTS.md` from your answers (see [Interview](#interview-decide-before-any-code-is-written)).
- **Plan skill:** writes a detailed plan one step at a time, checks every step in code and saves it as `PLAN.md`, which also works as a handover (see [Plans](#plans-and-handovers)).
- **Context management** that is safe for the chat template: older chat is replaced with a short summary when the context is nearly full. If that is not enough, old tool output is compressed, then whole turn groups are evicted. An `assistant(tool_calls)` is never separated from its `tool` results.

Runtime dependencies: `httpx`, `rich`, `prompt-toolkit`, `pydantic`. No LangChain or other frameworks.

---

## 1. Windows installation (PowerShell)

Requires Python 3.11+ (tested on 3.14).

### Use it from any terminal

Run this in the project folder:

```powershell
python -m pip install .
```

Then open any folder in a terminal and type `picocoder` or the short form `pico`. They are the same program. This works when Python's `Scripts` folder is on PATH.

This installs a copy, so moving or renaming the project folder does not break it. After changing the code, run the same command again to update the copy. To remove it: `python -m pip uninstall picocoder`.

### Development setup (tests)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
```

A venv stores absolute paths. **If you rename or move the project folder, delete `.venv` and run these commands again.**

If `Activate.ps1` is blocked, allow local scripts for your user once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Optional: install [ripgrep](https://github.com/BurntSushi/ripgrep) (`winget install BurntSushi.ripgrep.MSVC`) for faster `search_code`. Without it, a pure-Python search is used.

---

## 2. Ollama models and hardware tuning

```powershell
ollama pull qwen3.5:4b
ollama pull qwen3:4b
ollama pull qwen2.5-coder:3b
```

Only the first is required. `qwen3:4b` is the default for interviews and plans, and `qwen2.5-coder:3b` is the faster choice for simple edits. You can choose the model for each job, see [One model per job](#one-model-per-job).

### Which model?

Compared on 2026-12-16 with thinking off: 5 short reasoning questions (900-token limit) and 5 small coding tasks, one run each, so treat it as an indication:

| Model | Reasoning | Coding tasks | Writing speed |
| :--- | :--- | :--- | :--- |
| `qwen3.5:4b` | 5 of 5 | 5 of 5 | about 8.9 tk/s |
| `qwen2.5-coder:3b` | 0 of 5 (one was right but ignored the requested format) | 4 of 5 | about 14 tk/s |
| `qwen3:4b` | 1 of 5 (all five hit the limit while still reasoning) | 2 of 2, then stopped at 15 minutes | about 10.6 tk/s |

`qwen3.5:4b` is the default because it reasons best and really answers directly with thinking off. It writes more slowly than the coder model; use `/model code qwen2.5-coder:3b` when speed matters more.

Speed of the two older models, measured on 2026-12-15 (Ryzen 7 7730U, 16 GB RAM, Ollama 0.40.21, `num_ctx` 4096, prompts of about 1,200 tokens):

| Model | Runs on | Reading the prompt | Writing the answer |
| :--- | :--- | :--- | :--- |
| `qwen2.5-coder:3b` | CPU | 118-123 tk/s | about 13.7 tk/s |
| `qwen2.5-coder:3b` | integrated GPU | 81-84 tk/s | about 9.2 tk/s |
| `qwen3:4b` | CPU | 79-89 tk/s | 9.3-9.9 tk/s |
| `qwen3:4b` | integrated GPU | 60-82 tk/s | 6.2-10.6 tk/s |

**Review every diff.** In an earlier run, `qwen2.5-coder:3b` passed 11 of 12 small live tasks; the miss was a wrong file name in an answer. It also once emptied a file it had just created. Answer `n` to edits you did not ask for, use `/undo` for mistakes, and keep `/auto all` for folders you can lose.

### GPU: usually leave it off on integrated graphics

Run `ollama ps` while a model is loaded. `100% CPU` is expected on a laptop with integrated AMD graphics: Ollama finds the GPU, then skips it. Its log (`%LOCALAPPDATA%\Ollama\server.log`) says `dropping integrated GPU; to enable, set OLLAMA_IGPU_ENABLE=1`.

An integrated GPU shares system RAM with the CPU, so it has no memory speed advantage. In the table above it was slower in most runs. Turning it on mainly frees the CPU for other apps:

```powershell
setx OLLAMA_IGPU_ENABLE "1"
```

To go back, remove the variable:

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_IGPU_ENABLE", $null, "User")
```

### Optional memory settings

```powershell
setx OLLAMA_FLASH_ATTENTION "1"
setx OLLAMA_KV_CACHE_TYPE "q8_0"
setx OLLAMA_MAX_LOADED_MODELS "1"
setx OLLAMA_NUM_PARALLEL "1"
```

| Variable | Why |
| :--- | :--- |
| `OLLAMA_FLASH_ATTENTION=1` | Uses less memory for attention, and is needed for a quantized KV cache. |
| `OLLAMA_KV_CACHE_TYPE=q8_0` | Roughly halves context memory compared with the default f16 (576 MB for `qwen3:4b` at 4096). |
| `OLLAMA_MAX_LOADED_MODELS=1` | Keeps only one model in memory when you switch with `/model`. |
| `OLLAMA_NUM_PARALLEL=1` | Keeps one request slot; extra slots need more context memory. |

These memory settings were not benchmarked here. **Restart Ollama after any `setx`**: quit it from the system tray and open it again.

picocoder defaults to `num_ctx = 4096` and sends `keep_alive: "10m"`, so the model is not reloaded between turns.

### Troubleshooting

| Symptom | What to do |
| :--- | :--- |
| Normal use, short files, other apps open | Keep the default `--ctx 4096`. |
| Long files or many steps, and the status bar context often goes past ~3,000 tk (older output gets pruned), or the model reads the same file again | Use a larger context: `/ctx 8192` or `/ctx 10000` (saved for all projects). On a 16 GB laptop, `qwen3.5:4b` used about 3.4 GB at 10,000, against about 3.1 GB at 4,096, and seemed to work better on a project with long notes (seen in use, not measured). The first reply in a turn is slower with a longer prompt. |
| Disk light constantly on, answers take minutes, Task Manager shows memory > 90% | Go back to `/ctx 4096`, and close background apps. |
| Windows background apps eat RAM (Teams, Chrome, games) | Use `/model qwen2.5-coder:3b` (about 2.2 GB loaded, against 3.1 GB for `qwen3.5:4b`). |
| GPU shows 0% in Task Manager | Expected on integrated graphics. See the GPU section above. |
| `The reply is not complete` | The model repeated itself, or needed more than 3 continuations. Ask for a smaller part, or use `/plan` for plans. |
| It proposes an edit you did not ask for | Answer `n`. Small models do this; see "Which model?" above. |
| `Ollama sent nothing for 10 minutes` | picocoder waits up to 10 minutes between pieces of output, because Ollama sends nothing while the model writes a tool call, and one large file can take minutes on the CPU (Ctrl+C stops at once). If nothing had arrived yet, it retries once (first load from disk can be slow); if that repeats, lower the ctx. If it happens mid-reply, ask for a smaller file or fewer parts at once. |
| `… ran out of time after 10 minutes and was stopped` | Installs, new projects, builds and clones (`npm`/`yarn`/`pnpm` install, ci, add; any `npx`; `ng new`/`add`/`build`/`generate`; `pip install`; `git clone`; `terraform init`/`plan`/`apply`; `dotnet restore`/`build`) may run 10 minutes, like in `/build`; every other command 60 seconds. While a command runs, a line shows the time and its latest output (npm prints little until it ends, so mostly the time). When one runs out of time the turn stops, because its work may be half done (an incomplete `node_modules`): run the command it prints yourself, then carry on. Ctrl+C stops any command at once. |
| `The model sent a broken request twice` | Usually the file was too long for one reply. Ask for a smaller file, or one part at a time. |
| `Model '...' is not pulled` | Run the `ollama pull` command printed on screen. |
| `Cannot reach Ollama` | Start the Ollama app (or `ollama serve`). Check `--url` / `PICOCODER_OLLAMA_URL`. |
| Thinking text never appears | `qwen2.5-coder:3b` has no thinking mode, so `/think` has no effect on it. Older Ollama versions don't support the `think` field. picocoder falls back to `<think>` tags automatically. Updating Ollama is still recommended. |

---

## 3. Usage

### Interactive REPL

```powershell
cd C:\path\to\your\project
picocoder
```

The status bar is printed before each prompt:

```
[Model: qwen3.5:4b (CPU) | Think: OFF | Context: 1,840 / 4,096 tk | Auto: OFF]
──────────────────── You ─────────────────────
picocoder>
```

`(CPU)`, `(GPU)` or the split comes from Ollama, and is left out when the model is not loaded.

Each part of a turn has its own labelled line: `You`, `Thinking`, `Steps` (tool use) and `Response`. A timer runs while you wait, and each turn ends with a line like this:

```
──── answer began 12.4s · total 41.0s · Files changed: app.py ────
```

Time you spend answering y/n prompts is not counted. **Trust this line over the model's own words:** small models sometimes say they created a file when they did not. It covers the edit tools; if a shell command ran, the line says so, because that could have changed files too.

### Interview: decide before any code is written

Write "interview me", "grill me" or "question me" in your message, or use `/interview <idea>`. picocoder runs the interview itself, because small models did not follow a written instruction to do it:

1. `qwen3:4b` reads your message and proposes 5 to 8 open decisions. picocoder asks about one at a time, with three options labelled `(Recommended if you want ...)`, `(Good choice if you want ...)` and `(Best if you prefer ...)`, each with its trade-off. The model has no tools during this, so nothing can be edited or run.
2. Type a number, a number with a comment (`2, but keep it simple`) or your own answer.
   - **Extra questions:** when you type your own answer, it may add one more question ("who can delete albums") and ask it next, without asking you first; at most 4 are added. Use `/skip` for one you do not need.
   - **Skipped questions:** a topic your earlier answers already settle is skipped, and the line shows which of your words settled it.
3. At the end it writes `AGENTS.md` with your decisions, the open questions, a link to your "how to work with me" file and a short digest of it. You see the file and approve it first, and `/undo` removes it. An existing `AGENTS.md` keeps its content: only picocoder's marked section is added or replaced.

| During the interview | |
| :--- | :--- |
| `/skip`, `skip`, `next`, `pass` or "you pick" | Leaves the question open, with the first option noted as the assumed default |
| `/done` | Ends early and writes the file |
| `/stop` or Ctrl+C | Leaves without writing a file. Answers so far stay in the chat. |

It uses your model for plans (`qwen3:4b` by default) when it is installed, then goes back to the one you were using. Only one of them is in memory at a time. In live runs of one prompt, a full interview took 3 to 4 minutes plus your own answering time. **Check options you do not know:** in one run it offered "Angular's built-in auth module", which does not exist. Options for "what is left out of version one" are the weakest, so type your own answer there.

#### The open questions already in your notes

When your message asks for "open questions" (or "unanswered questions"), or says nothing about what to build ("question me one by one", or `/interview` on its own), picocoder asks the open questions written in your notes, not a new project's decisions. Code finds them, not the model:

- **Where:** `AGENTS.md` and every `*.md` in `contexts/`. If your message names a `.md` file in the project, only that file is read.
- **What counts:** the unticked list items under a heading that says "Open questions": `- [ ] question - assumed default: X`, `- topic (assumed default: X)` or a plain `- question`. Ticked items (`- [x]`) are skipped. The same question in two files is asked once and answered in both. At most 20 per interview; the rest wait for the next one.
- **Asking:** your own wording, with the file it comes from. Option 1 is the default your notes already assume, marked "(already assumed in your notes)"; the model writes the other options. Some noted defaults are wrong, so read option 1 too. Follow-up questions and "you already said" skipping are off here.
- **Writing, by code:** an answered line becomes `- [x] question - decided 2026-12-20: your answer` in the file it came from, and `AGENTS.md` gets the answer in a dated Decisions list in picocoder's section (a question from that section moves there). Each file is a diff you approve (Auto ON approves it) and `/undo` takes back. A skipped question stays as it was. A file you changed during the interview is left alone, with a warning. `/stop` changes no file.
- **Nothing found:** picocoder says so and asks "What do you want to build?". It never makes up a project. `/interview` on its own first asks "Ask the N open questions from …? [Y/n]".

It starts from the words in your message, so it can guess wrong; `/stop` leaves it. It needs a terminal where you can type.

### One-shot task

```powershell
picocoder "add error handling to backup.ps1"
```

### PowerShell error piping

```powershell
python broken.py 2>&1 | picocoder "fix this"
npm run build 2>&1 | picocoder "why does the build fail?"
```

Piped input is capped at 3,000 characters. It keeps the start and mostly the end, where the traceback usually is. After the pipe ends, picocoder reopens the console (`CONIN$`) so you can still answer `y/n` prompts. If no console is available, every prompt counts as **No**.

### Options

| Flag | Env variable | Default |
| :--- | :--- | :--- |
| `--model, -m` | `PICOCODER_MODEL` | `qwen3.5:4b` |
| `--ctx` | `PICOCODER_NUM_CTX` | `4096`, or what you saved with `/ctx` (range 2048–32768; above 6144 a note says how much memory it used here) |
| `--url` | `PICOCODER_OLLAMA_URL` | `http://127.0.0.1:11434` (on Windows, `localhost` adds 2 seconds per connection) |
| `--max-steps` | `PICOCODER_MAX_STEPS` | `40` tool rounds per message before `Continue? y/N`, or what you saved with `/steps`. `off` (or `0`) means no limit; at most 1000 |
| `--max-read-lines` | `PICOCODER_MAX_READ_LINES` | `200` |
| `--think` | `PICOCODER_THINK=1` | off |
| `--auto-edit` | — | off (edits only; commands still ask) |
| `--dangerously-auto-shell` | — | off. Auto ALL for this run only (not saved): every edit and command runs **without asking**. |
| `--resume` | — | off. Lists this project's saved conversations at start and continues the one you pick (see [Sessions](#sessions)) |
| `--continue` | — | off. Continues the newest saved conversation of this project without asking; also with a task: `pico --continue "next step"` |

CLI flags override environment variables, which override your saved choices (models, auto mode, context size, step limit) and the defaults. `--model` and `PICOCODER_MODEL` set the model for talk and code in that session only, `--ctx` and `PICOCODER_NUM_CTX` the context size, and `--max-steps` and `PICOCODER_MAX_STEPS` the step limit.

**Long turns.** A turn pauses with `Continue? y/N` after the step limit (40 rounds; `/steps off` removes it). Whatever the limit, it also pauses when **4 tool results in a row failed** (an `ERROR` result such as a file not found, an edit that did not match or a loop warning, or a command with an exit code other than 0) and shows the last error. Any success starts the count again; a command or edit you refused yourself does not count. Neither pause catches code that edits fine but does not build, so with `/steps off` and Auto ON, check the result (for example with a build) before you trust it.

The model is told today's date (your computer's local date), so it does not invent dates such as `2025-01-XX` in notes. Check dates in what it writes all the same: this was tested offline only.

### Slash commands

| Command | What it does |
| :--- | :--- |
| `/help` | Commands and shortcuts |
| `/map [path]` | Prints the repo outline without spending LLM tokens, and offers to pin it into the system prompt |
| `/think` | Toggles persistent thinking ON/OFF |
| `/model` | Shows the model for each job and the models you have |
| `/model <job> <name>` | Sets the model for `talk`, `plan` or `code` and remembers it |
| `/model <name>` | Sets talk and code together |
| `/ctx <int>` | Changes `num_ctx` live and remembers it for all projects |
| `/steps [n\|off]` | Shows or sets the tool rounds per message before pico asks to continue, saved for all projects. `off` means no limit (see Long turns) |
| `/edit <message>` | Sends a message with file edits allowed, even if it reads like a question |
| `/interview <idea>` | Starts the interview (see above). Without an idea, or with "open questions", it asks the open questions in your notes |
| `/plan <what>` | Writes a detailed plan and handover (see above) |
| `/build [step]` | Carries out `PLAN.md` step by step, or only the given step (see above) |
| `/compress` | Replaces the older chat with a short summary |
| `/undo` | Undoes the latest edit or file creation; repeat to go further back |
| `/context` | Token usage per role, tool schemas, files read, undo depth |
| `/clear` | Resets the conversation, loop guard and read history (keeps the rules file). The old chat stays saved for `/resume` |
| `/resume` | Lists this project's saved conversations and continues the one you pick (see [Sessions](#sessions)) |
| `/auto [off\|on\|all]` | Chooses the auto mode, saved for all projects. `/auto` alone switches between off and on (see [Auto modes](#auto-modes)) |
| `/exit`, `/quit` | Exit |

**Suggestions:** type `/` and the commands appear while you type. Press Tab or the arrow keys to pick one. Enter sends what is on the line.

**Keys:**
- **Ctrl+C** cancels only the current turn, including a running shell command, and returns to `picocoder>` at once, also while the model is still reading. A question that got no answer is removed from the chat.
- **Ctrl+Z, then Enter** exits (Windows). On other systems, **Ctrl+D** exits.

### One model per job

| Job | Used for | Default |
| :--- | :--- | :--- |
| `talk` | Questions, chat and plans asked for in a normal message | `qwen3.5:4b` |
| `plan` | `/plan` and `/interview` | `qwen3:4b` |
| `code` | Changing files, and every `/edit` | `qwen3.5:4b` |

Choose with `/model code qwen2.5-coder:3b`. Your choice is saved in `%USERPROFILE%\.picocoder\settings.json` for all projects; delete that file to get the defaults back.

picocoder switches by your wording: a change request uses `code`, a question or a request for a plan uses `talk`. When the wording does not say ("yes", "do it"), it stays on the model in use. A line tells you when it switches. This is a wording check, so it can guess wrong. A switch unloads the old model first and cost about 11 to 16 seconds in our test. With the defaults, talk and code use the same model, so nothing switches between them.

### Questions never change files

When every sentence in your message is a question or a request to look something up ("What port does app.py use?", "Explain calc.py"), `edit_file` and `create_file` are switched off for that message, even with `/auto` on. A dim line tells you when this happens.

Asking for a change keeps edits on, including "Can you fix this?" and "Why does it fail? Fix it." This is a wording check, so it can guess wrong. To allow edits on a message that looks like a question:

```
/edit what if the port was 9000?
```

In one-shot mode, word the task as an instruction: `pico "change the port to 9000"`. Shell commands are still available for questions, and still ask for confirmation first.

**"No files" is obeyed too.** When a message says "don't create any file", "no files", "without a file", "just the text" or "only in the chat", edits are off for that message in the same way, and no skill starts from it (no `/plan`, `/interview` or `/build`). The answer comes in the chat. Typing the slash command still starts the skill. This is a list of wordings, so an unusual one can be missed.

**An answer is never lost.** When a reply has no answer text and no tool request but does have thinking, picocoder shows the thinking as the answer under "Response · from the model's thinking" and keeps it in the chat, so your next message can build on it. This happened in a live session where the whole answer was counted as thinking.

**Raw record:** picocoder keeps the last 5 replies as they arrived in `.picocoder/last-replies.json`: the raw text, the thinking, the tool requests, whether a reply was cut off and continued, and the order in which thinking and text arrived (at most 20,000 characters per field). It holds only what the model wrote, stays in your project and is ignored by git. It is there to trace display problems; delete it whenever you like.

### Undo and backups

Every edit and overwrite saves the original bytes in memory and in `.picocoder/backups/`. That folder contains its own `.gitignore` with `*`, so it never shows up in git. `/undo` steps back through the whole session: it restores the exact bytes of edited files and deletes files that picocoder created.

### Plans and handovers

Ask for a "detailed plan" or a "handover", or use `/plan <what>`. A "handover prompt", "handover text" or "handover message" is answered in the chat instead, and so is any request that says not to create files. picocoder asks your model for plans (`qwen3:4b` by default) for an outline first, then writes every step on its own: actions, new and changed files, commands, a check and risks. That way no reply is long enough to be cut off. In live runs, 8 to 10 steps took about 4 to 10 minutes, depending on how many needed a correction and what else the computer was doing.

**Contradictions:** before `/plan` and before a normal message that asks for a plan, picocoder checks for demands that exclude each other, such as "zero downtime" with a 20-minute table lock. This takes about 15 seconds. If it finds one, it shows a warning and continues, and the model is told to deal with the conflict. Press Ctrl+C to stop and change your request. Requests under 6 words are not checked. In live tests it found 7 of 10 contradictions and raised 1 false alarm in 14 normal requests, so no warning does not mean the request is sound.

You approve the file before it is saved as `PLAN.md`. picocoder adds your decisions from `AGENTS.md` and instructions for whoever picks the work up, so you can hand the file to another agent. Ctrl+C stops and keeps the finished steps; a plan you stopped always asks before it is saved, also in Auto ON or ALL.

**What picocoder checks in each step**

| Check | What it finds |
| :--- | :--- |
| Commands | Commands that do not exist (`npm instal`, `aws s3api bucket create`), missing npm scripts, Linux or Mac commands, commands that write code into files, and creating the same project twice. Plan commands are only read, never run. `aws` commands are checked against the list that comes with your AWS CLI. |
| Packages | Names and exact versions that npm or PyPI does not have |
| Safety | AWS keys in an app that runs in the browser, real-looking keys, public buckets or links although you decided that data is private, rules that allow everything |
| Files | A file to change that neither exists nor is created by an earlier step, and paths outside the project |
| Decisions | A rival of a technology you decided on in `AGENTS.md`, for example Firebase Auth when the decision says Cognito |

A step with a problem is written once more. What is still wrong, or could not be checked, is listed under **Check first** in that step. A safety problem that stays is marked **Unsafe**, and `/build` refuses that step. Each correction adds the time of one more step.

**Empty folder:** for an Angular project, picocoder writes the first step itself: create the project with Angular 19 (`npx -y @angular/cli@19 new`). Steps that only "look at" existing code are left out, because there is none.

**Privacy:** to check packages in `/plan` and `/build`, picocoder sends their names to `registry.npmjs.org` and `pypi.org`. Packages your project already lists in `package.json`, `requirements.txt` or `pyproject.toml` are not sent, and neither are those in commands with their own registry. Without internet, the names are marked as not checked.

**Review the plan before building from it.** The checks know common tools and technologies only. They find only the safety problems in the table. They do not see wrong settings, other insecure advice, invented options such as `--foo`, or a conflict in plain words.

### Auto modes

| Mode | Edits | Safe commands | Other commands |
| :--- | :--- | :--- | :--- |
| `/auto off` | ask | ask | ask |
| `/auto on` | run alone | run alone | ask, and say why |
| `/auto all` | run alone | run alone | run alone |

The mode is saved in `~/.picocoder/settings.json` and counts in every new session. The status bar shows it (`Auto: ON`); Auto ALL is shown in red, with a warning when picocoder starts.

**Safe commands** (code decides, not the model): making folders inside the project, commands that only look (`dir`, `Get-ChildItem`, `Get-Content`), `git status`, `log`, `diff`, `show`, `init`, `add`, `commit`, package installs (`npm install`, `pip install`), builds, tests and version checks (`npm run build`, `npm test`, `ng build`, `pytest`, `node -v`).

**Everything else asks in Auto ON**, among others: deleting, moving or renaming files, writing files by command (`Set-Content`, `>`), `git push`, `reset`, `checkout`, `clean`, network and cloud commands (`curl`, `aws`, `vercel`), paths outside the project, code inside a command (`{ }`, `$( )`) and any command picocoder does not know. A chain such as `git status; Remove-Item x` asks as soon as one part is risky.

**Auto ALL** runs everything without asking, also deletes, `git push` and cloud commands. Turning it on needs a `y`. One wrong guess by the model cannot be stopped, and `/undo` does not take back what a command did. Use it for folders you can lose. Writes by the file tools outside the project still ask.

Installs count as safe: a misspelled or invented package name is installed without a question. Read the command panel that picocoder still shows.

**Help commands run alone in Auto ON** (they still ask in Auto OFF): a known tool, plain subcommand words and a help word, nothing else. `aws … help`, `npm … --help`, `pip … --help` or `pip help <command>`, `python -m pip … --help`, `git … -h`, `terraform … -help` (if installed), and `ng … --help` or `npx ng … --help` only when the project has its own Angular CLI in `node_modules`. `git … --help`, `git help` and `npm help <word>` open a browser on Windows, so they ask. `aws … help` is answered from the AWS CLI's own list of commands and flags, not its help page (one such page is 150,000 characters, far more than a small model's context); other help output keeps its first 3,000 characters.

**Why an `aws` command asks:** `aws --version` and help run alone; commands that only read (`describe-*`, `list-*`, `get-*`, `wait`, `aws s3 ls`, `aws sts get-caller-identity`) ask because "it reads your AWS account"; `aws configure` asks because it changes your AWS settings; everything else asks because it changes cloud resources.

### Commands are checked before they run

A small model writes command flags from memory, and often wrong (`aws cognito create-user-pool --pool-id`). Before any command is shown to you, in every auto mode, picocoder's code checks it:

- **`aws`:** the service, the command, every flag and the required flags, against the index the installed AWS CLI ships for its own tab completion. It takes about a millisecond and needs no network. Global flags (`--region`, `--profile`, `--output`, `--query`) are allowed everywhere; `--cli-input-json` counts as giving the required flags.
- **`npm`, `ng`, `git`, `pip`:** the subcommand (`npm instal` → "Did you mean `npm install`?").

A command with a problem is not run and you are not asked: you see one yellow line ("Sent back to the model, not run: …"), and the model gets what is wrong plus the real flags, required ones first, to try again. The second command sent back in one turn stops the turn. Without the AWS CLI, `aws` commands are not checked and ask as before. `/plan` and `/build` use the same flag checks on plan steps: a wrong flag is a problem the step is rewritten for, and `/build` stops before running it. Only flags are checked, not their values.

### Build from the plan

Type `/build`, or say "start implementing" or "next step" when the folder has a `PLAN.md`. `/build 3` does only step 3. picocoder goes through the open steps itself and asks the model for one file at a time.

1. **Check:** the step is checked again against your project as it is now. A step that is unsafe or does not fit is refused, and picocoder stops there.
2. **Commands:** each one is shown and needs your `y`, unless the auto mode runs it (in Auto ON: the build check, commits and safe commands). It may run for 10 minutes. Commands that ask for your input or send something away (`aws configure`, `git push`, `ng add`) are skipped and listed for you.
3. **Files:** shown as a diff, as usual. In Auto ON or ALL, they are saved without a question. Files over 120 lines are not rewritten: that part is for you.
4. **Build:** the build command is asked once per run. If the build fails, the model gets the errors and repairs its files, at most twice, or three times if each repair left fewer errors. A repair that makes it worse is taken back.
   - The file is shown to the model with line numbers (`L12: `, and `L12*: ` on the lines with errors). If the model copies the numbers back, picocoder removes them.
   - **Real library types:** for errors about a library in TypeScript, such as a property or export that does not exist or a wrong argument, picocoder reads the package's own type files in `node_modules` and gives the model the real declarations. For example, for `task.path` on an Amplify upload, the model sees that the task has `result: Promise<…>` and that the item has `path`. It follows the package's exports into up to 2 more packages, reads only files inside your project, and fetches nothing. It adds at most 1,200 characters to a repair. A line says when it does this. Python projects do not get this.
5. **Done:** the step is marked `[x]`. If the project uses git, picocoder offers a local commit. It never pushes.

When it stops, it says why. When repairs did not work, it shows the errors that are left, with the line of code and the real declaration it found, and writes them all to `.picocoder/build-stop.md`. Give that file to whoever fixes it: you or another agent. Correct the file it names and use `/build` again: it keeps your file and only checks it. A build that passes deletes `build-stop.md`. Ctrl+C also stops and keeps the finished steps.

**Not tested live:** whether the model really repairs more files with the real types. This was checked with offline tests, and the lookup was checked against the real `aws-amplify` 6 type files, without a model.

**What it does not do:** it does not test if the app works, and a passing build does not show that the code is secure. Read the files before you use them. Secrets are never written; `.env.example` gets the names only. Without a build command, a step is marked as done but reported as "Not checked".

**What to expect:** in a live test with `qwen3.5:4b` and an Angular, Cognito and S3 gallery, steps 1 to 3 of 10 were finished (creating the project about 2 minutes, steps 2 and 3 together about 5 minutes). Step 4 stopped with one build error left, for the user to correct. Expect to help now and then, most of all with code for newer libraries.

### Compress

`/compress` replaces the older chat with a short summary: decisions and facts, the files used, and your last request. It also runs by itself when the context is nearly full, and then keeps your newest request as it is. If the summary fails, the chat stays unchanged.

### Sessions

pico saves each conversation after every turn in the project's `.picocoder/sessions/` folder (git already ignores `.picocoder/`). An empty chat is not saved, and a turn stopped with Ctrl+C is saved as it stands. `/clear` starts a new session; the old one stays.

- `/resume` (or `pico --resume` at start) lists the saved sessions, newest first, with date, message count, size and the first words of your first message. Type a number; Enter cancels.
- `pico --continue` takes the newest one without asking, also with a task: `pico --continue "what was I doing?"`.
- The system prompt is built fresh, so today's date and your rules file are current. A chat bigger than your context now is shortened on your next message by the usual compress and trim. pico keeps your current model and says so if the chat used another one.
- A resumed chat is saved to a new file once it changes, so the saved one stays as it was, also when two terminals resume the same session.
- The newest 10 sessions per project are kept; older ones are deleted. Damaged files are skipped with a warning.
- `/undo` cannot take back edits made before the resume: the undo list lives only as long as pico runs (the backups stay in `.picocoder/backups/`).

**Privacy:** a saved session holds copies of everything the model read and every command output, so a secret the model ever read sits in `.picocoder/sessions/` until that session is deleted. You can delete the folder at any time.

How well a resumed chat works with a 10,000 context: recent turns come back as they were, older ones only as the summary `/compress` made. Live with `qwen3.5:4b`, `pico --continue "What is my project called?"` answered correctly from the saved chat.

### Project rules: `.picocoderrules`, `AGENTS.md` or `AGENT.md`

The first of these files found in the folder where you start picocoder (in any letter case) is added to the system prompt, cut to 1,600 characters. Keep it short: small models follow a few clear rules better than many. Starter template:

```text
# .picocoderrules
- Language: Python 3.11, PowerShell 5.1 scripts in /scripts.
- Style: 4-space indent, type hints, f-strings. No new dependencies.
- Tests: run `pytest -q` after changing Python code.
- Never touch: .env, secrets/, data/*.db
- Keep functions under 40 lines; add a docstring to new functions.
```

---

## 4. How it works (short)

| Module | Role |
| :--- | :--- |
| `picocoder/config.py` | Settings (defaults < env < CLI) and the rules-file loader |
| `picocoder/prompts.py` | System prompt of about 330 tokens. It is Windows-aware and appends `/no_think` when thinking is off. |
| `picocoder/intent.py` | Decides whether a message is only a question, or says not to create files |
| `picocoder/display.py` | Labelled sections, live view with timer, closing line |
| `picocoder/skills/` | Built-in skills: `interview.py` with `open_questions.py` for the questions in your notes, `plan.py`, `build.py` for `/build`, `type_facts.py` for the real library types in repairs, `plan_checks.py` and `safety_checks.py` for the checks of plan steps, and `conflicts.py` for contradictory requests |
| `picocoder/command_check.py` | Checks commands and flags against the installed AWS CLI's own index and the known subcommands of `npm`, `ng`, `git` and `pip`; answers `aws … help` from that index |
| `picocoder/command_safety.py` | Which commands Auto ON runs alone (the safe list and help-only commands), and why the others ask |
| `picocoder/settings.py` | Reads and saves your model for each job |
| `picocoder/cancel.py` | Lets Ctrl+C stop a network request at once |
| `picocoder/completion.py` | Suggestions while typing a `/` command |
| `picocoder/compress.py` | Summary of the older chat |
| `picocoder/safety.py` | Workspace sandbox, coloured diffs, prompts, `UndoManager` |
| `picocoder/context_manager.py` | Token estimate (`len/3.5`), status bar, regex repo outline, template-safe pruning (starts at 75% of `num_ctx`) |
| `picocoder/tools.py` | The 7 tools, the 3-tier matcher, CRLF/BOM preservation, PowerShell runner (UTF-8, output read as it arrives for the live line, 60 s timeout or 10 minutes for installs and builds, smart truncation) |
| `picocoder/llm.py` | Ollama streaming client:<br>• `think` field with an HTTP 400 fallback<br>• `<think>` parser that handles tags split across chunks<br>• tool-call normalizer and aliases<br>• loop detector |
| `picocoder/main.py` | REPL, one-shot and pipe modes, slash commands, Ctrl+C handling |

**Context budget at the default 4096:**
- System prompt: about 330 tk.
- Tool schemas: about 515 tk.
- That leaves about 2,200 tk for the conversation before pruning starts at 3,072.

Run the tests (offline, no Ollama needed):

```powershell
pytest -q
```

**Known limits:**
- A 3–4B model still makes mistakes on multi-file refactors. Give it one focused task at a time.
- Token counts are estimates (`len/3.5`), not real tokenizer counts.
- If a model writes a bare `</think>` without the opening tag, the live view may briefly show reasoning as normal text. The final message is corrected.
