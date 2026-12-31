# ferrite

A small, experimental agent harness in Python, drawn natively in the [Tern](https://github.com/stencil-hq/tern) terminal and as text in any other. Use it with your ChatGPT or Claude plan, DeepSeek, OpenCode Go or a model on your own machine.

![ferrite made four slow functions faster, and shows their times before and after in a table and a chart](docs/chat.png)

> [!WARNING]
> The model changes files and runs shell commands and Python code without asking first, with everything your user account may do. A mistake can delete or change files. Use it where you can live with that. Web pages and files it reads can also try to talk it into something.

## Models

| Provider | How you sign in | |
|---|---|---|
| **OpenAI** | ChatGPT plan, in the browser | Uses the same service as Codex, but says that it is ferrite. No Codex installation is needed, and one you have keeps its own sign-in. OpenAI does not document this service for other apps, so it can change. |
| **Anthropic** | Claude plan, in the browser | An unofficial integration that sends requests the way Claude Code does. [Anthropic does not allow third-party applications to use Claude subscription credentials](https://code.claude.com/docs/en/legal-and-compliance#authentication-and-credential-use) and may reject requests. |
| **DeepSeek** | [API key](https://platform.deepseek.com/api_keys) | Billed by use. Flash sees pictures; Pro does not. |
| **OpenCode Go** | [API key](https://opencode.ai/console) | A subscription to GLM, Kimi, Qwen, MiniMax and others. New, and not yet tried with a real subscription: please [report](https://github.com/lyc-aon/ferrite/issues) what does not work. |
| **Your own server** | `--url` | Any server with the Anthropic Messages API. Tested with SGLang and Qwen4 35B. |

Is yours missing? Most services with an API key take [one short file](CONTRIBUTING.md#add-a-provider).

## What it does

**Tools**

- **Shell commands**, with their output live in the chat, and **background jobs** for servers and long builds. When a job ends, the model is told and goes on with its work.
- **Python**, in a session that stays open for the whole chat, so what the model has loaded or defined is still there for its next step. It sees the charts and pictures its code makes. It uses the project's own Python if there is a `.venv`, and otherwise yours.
- **Reading and editing files**, with a diff of every change in the chat. Models that can see also look at pictures and PDFs, such as a screenshot they just made.
- **Searching the web and reading pages.** Searches go to [Exa](https://exa.ai), which allows some without a key; set `EXA_API_KEY` to use your own.
- **[Interactive pages](#interactive-pages)**: the model uses a browser you can watch in a picture-in-picture in Tern, or a headless one elsewhere.
- **[MCP servers](#mcp-tool-servers)**, with each tool allowed one by one.
- Up to four reads and searches run at once. Everything that changes something runs in order.

**Working together**

- **[Steer it while it works](#while-ferrite-works).** A message does not have to wait for a long command to finish, and commands such as `/usage` work at any time.
- **A to-do list** for longer work, which the model keeps while you watch. It survives compaction, `/resume` and rewinding. If the model stops with tasks left, it is asked once to go on.
- **Questions in a form.** When a choice is yours, the model can ask, several questions at once if need be. Pick with ↑/↓ and Enter or a click, tick several with Space, go back with ⇧Tab, or just type an answer of your own.
- **Suggested messages.** After a reply, the model guesses what you might say next; Tab takes the guess. `/suggest` turns them off.

![A form with three questions, the first one open](docs/questions.png)

**Long chats**

- **Compaction.** At 80% full by default, the model writes a handoff with the task, the evidence and the next steps. Recent turns stay as they are, and it can still look up any earlier tool result.
- **Saved chats.** `/resume` lists those of all folders, this one's first. Each gets a name and, in Tern, an icon from a model. A chat open in another ferrite is locked.
- **[Rewind](#rewind-a-conversation)** to an earlier message in a separate chat, or type `.` to [go on](#continue-a-task) after a stop.
- **[Prompt caching](#prompt-caching)** with every provider that has it, so long chats stay quick and cheap.

**In the window**

- **Diagrams, sketches and math** in replies, in Tern, in your theme's colors.
- **Charts under tables**, in Tern. If a table compares numbers of one kind, ferrite adds bars, or lines where the rows follow each other in time. They come from the table itself, not from the model.
- **[Attachments](#sending-files).** Tern shows zoomable images, PDF previews and native audio and video players. Text terminals show color thumbnails, first pages, waveforms and sampled frames.
- **Effort levels** that match what each model really has, plus `auto`, which asks the same model to rate each new request, from low through xhigh. Choose max yourself. If the rating takes over four seconds, ferrite uses high.

Ferrite also knows where its own source is, so you can ask it about itself.

The to-do list and the question form follow [Oh My Pi](https://github.com/can1357/oh-my-pi), and the Anthropic sign-in follows [Hermes Agent](https://github.com/NousResearch/hermes-agent).

## Install

You need [uv](https://docs.astral.sh/uv/). It gets Python 3.12 or newer if you do not have it.

```sh
uv tool install git+https://github.com/lyc-aon/ferrite@stable
```

`uv tool upgrade ferrite` gets you the next release, and [CHANGELOG.md](CHANGELOG.md) says what is new in it. Leave out `@stable` for the newest code, which may have rough edges.

The chat looks best in Tern, but works in any modern terminal on macOS and Linux.

## Use

```sh
ferrite                          # chat
ferrite login                    # choose a provider or saved account
ferrite login chatgpt            # sign in with ChatGPT
ferrite login anthropic          # sign in with Anthropic
ferrite login deepseek           # add an API key; also: opencode
ferrite logout                   # sign out of one account
ferrite --tui                    # chat drawn as text, even in Tern
ferrite "What does this do?"     # one answer
git diff | ferrite "Review this" # the same, with the output of another command
ferrite -a photo.jpg -a notes.txt "Compare these"
ferrite -c                       # go on with the last chat in this folder
ferrite -c "And the tests?"      # the same for one answer
ferrite --profile tester         # with a role, settings and chats of its own
ferrite --url http://HOST:PORT   # another model server
```

The model server defaults to `http://127.0.0.1:30000`. `FERRITE_API_KEY` is for that server only.

Use `/login` in a chat or `ferrite login` in the shell. If the browser doesn't open, copy the short link into a browser on the same computer. ChatGPT only returns to port 1455 or 1457, so finish any other Codex sign-in first. It expires when the attempt ends. Press Esc in chat or Ctrl+C in the shell to cancel.

Choose **Add account** to keep another login, or use `ferrite login chatgpt new` or `ferrite login anthropic new`. Choose a saved account to switch, or the active account to reconnect. Account numbers distinguish workspaces with the same email. Only the selected account for each provider is used; ferrite never rotates accounts. Choose a model with `/model`.

Signing out clears the selected account's tokens locally. For ChatGPT it also requests revocation. Anthropic sign-out is local only.

Ferrite checks an API key before saving it to a file of its own in the config folder, which only your user can read. Without a saved key it uses `DEEPSEEK_API_KEY` or `OPENCODE_API_KEY`. `/logout deepseek` removes the saved one.

| Command | |
|---|---|
| `/attach PATH …` | add files to the next message by path; **Ctrl+T** or **+ Attach** keeps your draft |
| `/detach N`, `/detach` | remove file number N (starting at 1), or clear all |
| `/settings` | change saved preferences for both interfaces |
| `/mcp` | connect tool servers, check their status and allow individual tools |
| `/model` | choose a model; so does ^L |
| `/effort` | how hard to think; ⇧⇥ moves to the next level |
| `/compact`, `/compact WISH` | shorten a long chat now; you can say what to keep, such as `/compact keep the database details` |
| `/agents` | list loaded AGENTS.md files · `/agents reload` reread |
| `/jobs`, `/jobs stop N` | what runs in the background; stop one, or all without a number |
| `/suggest` | suggested messages on or off |
| `/new` | start over |
| `/resume` | go on with an earlier chat |
| `/rewind` | edit an earlier message in a separate chat |
| `/rename NAME` | name this chat yourself |
| `/usage` | what is left of your Claude and ChatGPT plans, and when it resets |
| `/login`, `/logout` | add, switch, reconnect or sign out of an account |
| `/help`, `/quit` | |

### Provider retries

If the connection drops or the provider is temporarily busy, Ferrite retries the same model request up to six times. Waits start around half a second and double up to eight seconds, with a little randomness. Ferrite honors longer `Retry-After` delays up to 60 seconds. If the provider asks for more, it reports the error instead of retrying early. The working line shows the attempt and countdown. Esc stops the wait; queued messages work as usual.

Ferrite keeps completed tool results. It can discard unfinished reasoning and unexecuted calls, but won't replay a reply once answer text has appeared. Sign-in failures and known quota limits stop immediately. Compaction gets two retries per summary request; naming, suggestions, automatic effort selection and model discovery get one each. Auto still has its four-second deadline.

### Prompt caching

Services charge far less for the part of a request they have seen before. Ferrite only adds to the end of a conversation, so each request can reuse the one before it. On Claude plans it asks Anthropic to cache the system prompt and conversation for an hour after each use. On ChatGPT plans it sends a `session-id` made from the first message, which leads back to the same cache, also after `/resume` or a rewind.

Chats with GPT models keep a connection open, so that each step only sends what is new. That is quicker, and what lets a message through while the model works. If the connection is lost or cannot be made, Ferrite sends the whole chat again, which finds the same cache.

DeepSeek and the services behind OpenCode Go cache by themselves, and Ferrite sends earlier thinking back unchanged so that they can. DeepSeek has a cache for each effort level, so the first message after a change of effort, also by Auto, is read anew.

A handoff reuses the same tools, instructions and older messages, even passing test logs, and adds its directions at the end. GPT models and newer Claude models are kept from using tools for it. Ferrite never runs calls from a summary. After compaction, the new note starts a new message prefix.

Cache hits depend on the provider, prompt size, timing and an exact prefix match. Changing models, tools or instructions can cause a miss. So can another effort, except on newer Claude models: there Ferrite adds the change after your next message and leaves the rest as it was, so it does not affect a task already running. When pictures and documents from tools exceed 16 MiB (64 MiB on Claude models with a 1M context), Ferrite leaves out the oldest, about a quarter of that at a time, so that not every new one costs a miss. Ferrite doesn't request cache writes for suggestions, effort ratings or the separate text pieces of an oversized chat.

### Startup

Ferrite remembers model names, context limits and capabilities for up to 24 hours in `models/` in its config folder. A matching model is ready to use while Ferrite checks the providers in the background. `/model` shows the list and requests a refresh. First runs, expired entries and cache misses use live discovery. The cache is separate for each server and sign-in; it doesn't store tokens or prompts. Deleting `models/` just makes the next launch rediscover models.

### Settings

Open `/settings` in Tern or the text interface. ↑/↓ selects a row, ←/→ or Enter changes it, and Esc closes the panel. Changes apply immediately and are saved in `settings.json` in Ferrite's config folder. Other windows pick up saved defaults when restarted. `--model` and `--effort` override startup defaults; `/effort` and Shift+Tab change the current run only.

Choose the model, default effort, suggested messages, when to compact (60–90% of context), reasoning visibility, whether tool results start expanded, and parallel reads (1, 2, 4 or 8). Hiding reasoning only changes the display. The AGENTS.md row lists the loaded instruction files.

**Tool access** defaults to Full. Read only permits only `read`, `search`, the to-do list and questions to you; Off disables model tool calls. The web switch disables built-in searches, URL reads and the Python browser helper. These controls do not sandbox shell commands or Python, restrict which local files can be read, or stop existing background jobs.

### Interactive pages

Ask ferrite to try a page, for example, “Open the local app, test the city picker and show me the result.” In Tern it opens a new picture-in-picture over the current pane. It doesn't attach to your existing tabs. No extension or extra package is needed there. Use `show=False` to keep the page off screen.

The model can do this in the existing Python tool, across several calls:

```python
page = browser.open("http://localhost:3000")
print(page.snapshot())
page.fill("City", "Venice")
page.click("Save")
page.screenshot()
```

Use exact labels and button text, or in Tern a reference like `e3` from the current snapshot. `page.evaluate("() => document.title")` runs JavaScript. `page.goto(url)` navigates and `page.close()` closes just that page. Ending or resetting the Python session closes its tabs. Page content and screenshots can go to the model and into the saved chat; keep secrets and credential forms out of them.

Outside Tern the helper uses optional headless Chromium. To enable it, install `playwright>=1.49` in the Python environment the project uses and run `python -m playwright install chromium --only-shell` there. Ferrite doesn't install browsers automatically.

### MCP tool servers

Use `/mcp` or **MCP servers** in `/settings`. Ferrite supports local stdio servers and remote Streamable HTTP servers (HTTPS except on loopback). Examples:

```text
/mcp add blender uvx mcp-for-blender
/mcp add docs https://example.org/mcp
/mcp auth docs DOCS_TOKEN
```

**New servers start off.** Select a server and press Enter to connect, then select each tool you want to allow. Esc closes the panel. For Blender, start the [Blender MCP add-on](https://github.com/ahujasid/mcp-for-blender) in Blender first. Allow just `get_scene_info` to try inspecting a scene. `execute_blender_code` can run Python inside Blender and change your work.

Only enable servers you trust. Local commands run as you, starting in your home folder. A server can receive tool arguments, and its approved tool definitions and results go to your model provider. Ferrite never discovers servers from a project. **Full** tool access is required, independently of the built-in web switch. Allowed tools run without further prompts, one at a time. Ferrite handles text, structured results and inline PNG, JPEG and WebP images. This is a tool client, not an MCP prompt or resource browser.

`/mcp auth` takes the **name** of an environment variable containing a bearer token, not the token itself. Set it before launching Ferrite. Use `/mcp auth docs -` to clear it. Don't put secrets in URLs or command arguments. For local servers, `env` maps child variable names to variable names in Ferrite's environment, e.g. `"env": {"API_KEY": "DOCS_TOKEN"}`. The SDK also passes a small default environment including `PATH` and `HOME`.

Servers and permissions are saved in `~/.config/ferrite/mcp.json` (or `$XDG_CONFIG_HOME/ferrite/mcp.json`), under `mcpServers` keyed by server name. Each entry uses `command` with optional `args` and `env`, or `url` with optional `tokenEnv`, plus `enabled` and a `tools` allowlist. Use `/mcp reload` after editing the file, changing permissions in another window, or to reconnect after an error. `/mcp remove NAME` forgets a server. Leaving a chat closes its connections; enabled servers connect on the next request or when opening `/mcp`.

### Composer shortcuts

Type `/` at the start of a message to see commands and their descriptions. Keep typing to narrow the list, then use ↑/↓ and Tab or Enter to fill in the command. Add any arguments before pressing Enter to run it. A fully typed command still runs on the first Enter.

Type `@` at the start of a word to search for files and folders under the current directory. `@agt` can find `src/agent.py`. Use ↑/↓ to choose, Enter or Tab to insert the path, or Esc to dismiss. This inserts text, not file contents; use `/attach` for a preview. The search skips hidden entries, symlinks and common build and dependency folders, and stops at 20,000 paths or about two seconds.

Press Tab after a partial path such as `src/ag`, `../do` or `~/dev/fer`. One match fills it in; several open a list you can narrow by typing. Directories end in `/` so you can keep going. Names with spaces are quoted for `/attach`. Type a leading dot to include hidden names. With an empty message, Tab still accepts the suggested reply.

### Instructions from AGENTS.md

Ferrite loads personal instructions from `~/.config/ferrite/AGENTS.md` (or `$XDG_CONFIG_HOME/ferrite/AGENTS.md`). It then looks for `AGENTS.md` in each parent directory from the filesystem root down to the working directory. More specific instructions take precedence. It doesn't scan subfolders.

Project instructions load automatically, including in one-shot prompts. Run `/agents` to see the paths. In an unfamiliar checkout, use `--system TEXT` to skip these files and supply your own instructions.

Instructions are snapshots. `/new`, resuming a chat and `/agents reload` discover them again. One-shot prompts report skipped files on stderr. Use regular UTF-8 files, not symlinks. There’s no combined size limit. Ferrite skips individual files over 4 MiB rather than truncating them. Loaded instructions must still fit in the model’s context alongside the conversation. `/agents` shows file sizes and an estimated token count for loaded instructions.

### Rewind a conversation

Use **`/rewind`** or tap **Esc twice** with an empty composer while idle. Your messages appear newest first. Search by words, attachment name or message number (like `#12`). Use ↑/↓ or PgUp/PgDn to preview a message and what came just before it. Press Esc to cancel.

**Enter** opens a separate chat ending just before that message. The message and its original attachments are back in the composer. Edit or replace them; nothing is sent until you submit. The original chat stays in `/resume`. Rewind doesn't change files or undo commands.

### Continue a task

Type **`.`** alone and press **Enter** to pick up where Ferrite stopped, including after `/resume`. Ferrite resends an unanswered request with its original attachments or asks the model to continue from the existing answer and tool results. The dot isn't a chat message and doesn't grant new permissions. With files attached, `.` is ordinary text, as is `c`.

During a streaming reply, `.` interrupts the stream and resumes from there. A pending steer takes priority. The shortcut does nothing during tool execution, compaction or an automatic retry wait.

### While ferrite works

| Key | |
|---|---|
| Enter | **Steer** the current task. GPT-6 models get the message while they still think, and can stop before they act on something else; a check mark shows that it arrived. Other models get it at their next step, after the current reply and the tools it called. A command does not hold it up: it goes on as a background job, and the model hears when it ends. |
| Enter with an empty composer | **Steer now.** While a steer is queued, press Enter at any time to interrupt the reply, or Python code and other tools, and send the oldest pending steer. A double tap never ends a command, follow-ups alone never interrupt, and compaction still finishes first. |
| Ctrl+Enter or Ctrl+Q | **Follow up** after the task finishes. |
| Alt+↑ or Shift+↑ | Take the last queued message back into the composer, files included. Use Ctrl+Enter or Ctrl+Q to send it again as a follow-up. |
| Esc | Stop the reply or command. Unsent messages become drafts, not new tasks. |
| `/usage`, `/jobs`, … | Commands work at any time. Only `/new`, `/resume`, `/rewind` and `/compact` have to wait, as they replace the chat. |

Pending messages appear above **Working**. Steers go first, then follow-ups, one at a time in each group. In Tern the arrow means steer, a check mark that the model has it already, the clock means follow up, and **Edit** takes back the last message. If you were still typing, your draft is kept too. Use Alt+↑ to cycle through unsent drafts once the queue is empty. Only delivered messages go into the saved chat.

Outside Tern, the chat works with keys and the mouse:

| Key | |
|---|---|
| PgUp, PgDn, wheel | scroll; PgUp at the top shows earlier steps |
| ^O | unfold all reasoning and output; a click unfolds one part |
| ⌥⏎ | new line, where the terminal does not pass on ⇧⏎ |
| ^Z | undo typing |
| drag, then ^C | copy |

### Sending files

Drop files on the window, or copy them and paste. They are attached at once and your draft stays as it is; you can do this during a reply, for the next message. **Ctrl+V** attaches a copied file or picture, such as a screenshot, in terminals that do not paste those themselves. On Linux it needs `wl-paste` or `xclip`. Over SSH, the clipboard and the files are those of the machine ferrite runs on.

Pasted text is taken for files only if it is nothing but full paths of files that exist. Anything else, folders included, stays text. To type a path, press **Ctrl+T** or use `/attach "field notes.pdf" clip.mp4`. Click a draft tile in a text terminal or its × in Tern to remove it. You can send files without text.

The model gets the local path for its tools and, where possible, a snapshot:

| File | Sent with the message |
|---|---|
| Image | First frame, up to 1536 pixels on the long side |
| PDF | Original up to 5 MiB on ChatGPT and Claude; otherwise first page and a text excerpt with Poppler |
| Video | Up to three sampled frames, not the soundtrack |
| Audio | Waveform of up to five minutes, not a transcript |
| Text | First 32 KiB |
| Other binary or unavailable preview | Path, type and size only |

Install FFmpeg 7+ and Poppler for local video, audio and PDF previews (`brew install ffmpeg poppler` on macOS). A model must accept the image or document inputs sent to it. Up to eight files and 16 MiB of encoded media fit in one message. Saved chats keep these inputs. Tern can play or browse the original while it remains in place; replay to a model uses the saved snapshot.

### Profiles

A profile is ferrite in a certain role. Make a folder for it and say what it is for:

```sh
mkdir -p ~/.config/ferrite/profiles/tester
echo "You test what others build. You report problems and do not fix them." \
  > ~/.config/ferrite/profiles/tester/AGENTS.md
ferrite --profile tester
```

It reads that after your own `AGENTS.md`. Model, effort and other settings start out as yours, and changing them in a profile only changes them there. Chats and MCP servers are separate too; sign-ins are shared.

### From another program

`ferrite --json` has no window. It takes orders as lines of JSON, such as `{"do": "send", "text": "hello"}`, and reports what it does the same way. [`pipe.py`](src/ferrite/pipe.py) lists them. With `FERRITE_BROWSER=http://127.0.0.1:9222`, its Python session opens pages in a Chromium that already runs with that debugging port.

## Good to know

- What the model reads, and what its commands print, goes to whichever model you picked. What it searches for goes to Exa.
- Compaction doesn't change saved results. After compaction the model can use `read` on `history://` to list earlier tool results in this chat, then read a listed address such as `history://2/1` for the saved text. This works after resume, respects tool access settings and never reruns a command or reopens a file. It can't recover output that was never captured, or replay media.
- Your sign-ins and your chats, including what the model read, are kept in `~/.config/ferrite` (or `$XDG_CONFIG_HOME/ferrite`), readable only by you. Pasted pictures are kept there too, in `pastes`.

## How it works

Everything runs on one asyncio event loop.

| | |
|---|---|
| [`agent.py`](src/ferrite/agent.py) | the agent loop: ask the model, run the tools it calls, make room when the chat is full, and go on until it is done |
| [`chat.py`](src/ferrite/chat.py) | the conversation, and what of it the model gets to see |
| [`compact.py`](src/ferrite/compact.py), [`handoff.py`](src/ferrite/handoff.py) | writing the note that replaces older turns, folding passing tests and recording facts |
| [`tools.py`](src/ferrite/tools.py), [`shell.py`](src/ferrite/shell.py), [`edits.py`](src/ferrite/edits.py), [`python.py`](src/ferrite/python.py), [`jobs.py`](src/ferrite/jobs.py), [`web.py`](src/ferrite/web.py) | what the model can do |
| [`kernel.py`](src/ferrite/kernel.py), [`browser.py`](src/ferrite/browser.py) | the separate process that runs the model's Python code, and the browser pages it opens |
| [`backends/`](src/ferrite/backends) | the providers, one file each, and their formats: Anthropic Messages, OpenAI Responses and Chat Completions, as one stream of events |
| [`auth.py`](src/ferrite/auth.py), [`keys.py`](src/ferrite/keys.py), [`login.py`](src/ferrite/login.py) | browser sign-in, API keys and account selection |
| [`sessions.py`](src/ferrite/sessions.py) | saved chats, one line of JSON for everything that happened |
| [`app.py`](src/ferrite/app.py), [`mcp_panel.py`](src/ferrite/mcp_panel.py) | commands, and what goes on beside the chat; the same for both interfaces |
| [`tern/`](src/ferrite/tern), [`tui/`](src/ferrite/tui) | the two ways to show it |
| [`pipe.py`](src/ferrite/pipe.py) | the same for other programs, without a window |

## Tests

```sh
uv run python scripts/check.py
```

This runs the tests, the type checker and the linter, in about ten seconds. They need no network access, model or account. To change something, see [CONTRIBUTING.md](CONTRIBUTING.md), and [AGENTS.md](AGENTS.md) if an agent does it for you.

## License

[MIT](LICENSE). The list of icons comes from [Nerd Fonts](https://github.com/ryanoasis/nerd-fonts), also MIT.
