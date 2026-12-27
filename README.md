# ferrite

A small, experimental agent harness in Python, drawn natively in the [Tern](https://github.com/stencil-hq/tern) terminal and as text in any other. It talks to local models, OpenAI and Anthropic.

![ferrite reading its own source to explain how compaction works](docs/chat.png)

> [!WARNING]
> The model runs shell commands without asking first, with everything your user account may do. A mistake can delete or change files. Use it where you can live with that.

## What it does

- **Local models** on any server that speaks the Anthropic Messages API. Tested with SGLang and Qwen4 35B.
- **OpenAI models** through [Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source). Usage counts toward your plan.
- **Anthropic models** through direct browser OAuth and the Messages API, without a Claude Code installation. Ferrite uses the same native OAuth request format as [Hermes Agent](https://github.com/NousResearch/hermes-agent): Claude Code betas and headers, the Claude Code system marker, and `mcp__` tool names mapped back to Ferrite's tools. This is an unofficial integration. [Anthropic does not allow third-party applications to use Claude subscription credentials](https://code.claude.com/docs/en/legal-and-compliance#authentication-and-credential-use) and may reject requests.
- **Shell commands**, with their output live in the chat. Esc stops a command and everything it started.
- **Reading files and folders**, in parts sized to the model's context. ferrite also knows where its own source is, so you can ask it about itself.
- **Compaction.** When a chat is 80% full, the model writes a note that replaces the older part. If a chat no longer fits at all, it is summarized in pieces and the last message is sent again.
- **Saved chats.** `/resume` lists them. Each gets a name from a model, which also shows on the tab, and an icon in Tern: GPT-6 Luna names chats with OpenAI models, and a local model names its own.
- **Suggested messages.** After a reply, the model guesses what you might say next; Tab takes the guess. Each guess is an extra request; `/suggest` turns them off.
- **Effort levels** that match what each model really has, plus `auto`, where the model first rates how hard the question is.

## Install

You need [uv](https://docs.astral.sh/uv/). It gets Python 3.12 or newer if you do not have it.

```sh
uv tool install git+https://github.com/lyc-aon/ferrite
```

The chat looks best in Tern, but works in any modern terminal on macOS and Linux.

## Use

```sh
ferrite                          # chat
ferrite login                    # choose a provider or saved account
ferrite login chatgpt            # sign in with ChatGPT
ferrite login anthropic          # sign in with Anthropic
ferrite logout                   # sign out of one account
ferrite --tui                    # chat drawn as text, even in Tern
ferrite "What does this do?"     # one answer
ferrite -c                       # go on with the last chat in this folder
ferrite --url http://HOST:PORT   # another model server
```

The model server defaults to `http://127.0.0.1:30000`. `FERRITE_API_KEY` is for that server only.

Use `/login` in a chat or `ferrite login` in the shell. If the browser doesn't open, copy the short link into a browser on the same computer. It expires when the attempt ends. Press Esc in chat or Ctrl+C in the shell to cancel.

Choose **Add account** to keep another login, or use `ferrite login chatgpt new` or `ferrite login anthropic new`. Choose a saved account to switch, or the active account to reconnect. Account numbers distinguish workspaces with the same email. Only the selected account for each provider is used; ferrite never rotates accounts. Choose a model with `/model`.

Signing out clears the selected account's tokens locally. For ChatGPT it also requests revocation. Anthropic sign-out is local only.

| Command | |
|---|---|
| `/model` | choose a model; so does ^L |
| `/effort` | how hard to think; ⇧⇥ moves to the next level |
| `/compact` | shorten a long chat now |
| `/suggest` | suggested messages on or off |
| `/new` | start over |
| `/resume` | go on with an earlier chat |
| `/rename NAME` | name this chat yourself |
| `/login`, `/logout` | add, switch, reconnect or sign out of an account |
| `/help`, `/quit` | |

Esc stops a reply or a command.

Outside Tern, the chat works with keys and the mouse:

| Key | |
|---|---|
| PgUp, PgDn, wheel | scroll; PgUp at the top shows earlier steps |
| ^O | unfold all reasoning and output; a click unfolds one part |
| ⌥⏎ | new line, where the terminal does not pass on ⇧⏎ |
| ^Z | undo typing |
| drag, then ^C | copy |

## Good to know

- What the model reads, and what its commands print, goes to whichever model you picked.
- Your sign-ins and your chats, including what the model read, are kept in `~/.config/ferrite` (or `$XDG_CONFIG_HOME/ferrite`), readable only by you.

## How it works

Everything runs on one asyncio event loop.

| | |
|---|---|
| [`agent.py`](src/ferrite/agent.py) | the agent loop: ask the model, run the tools it calls, make room when the chat is full, and go on until it is done |
| [`chat.py`](src/ferrite/chat.py) | the conversation, and what of it the model gets to see |
| [`compact.py`](src/ferrite/compact.py) | writing the note that replaces older turns |
| [`tools.py`](src/ferrite/tools.py), [`shell.py`](src/ferrite/shell.py) | what the model can do |
| [`backends/`](src/ferrite/backends) | the Anthropic Messages and OpenAI Responses APIs, as one stream of events |
| [`auth.py`](src/ferrite/auth.py), [`login.py`](src/ferrite/login.py) | browser sign-in and account selection |
| [`sessions.py`](src/ferrite/sessions.py) | saved chats, one line of JSON for everything that happened |
| [`app.py`](src/ferrite/app.py) | commands, and what goes on beside the chat |
| [`tern/`](src/ferrite/tern), [`tui/`](src/ferrite/tui) | the two ways to show it |

## Tests

```sh
uv run pytest
uv run pyright
uv run ruff check
uv run ruff format --check
```

They need no network access, model or account.

## License

[MIT](LICENSE). The list of icons comes from [Nerd Fonts](https://github.com/ryanoasis/nerd-fonts), also MIT.
