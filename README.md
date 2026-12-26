# ferrite

A small, experimental agent harness in Rust, drawn natively in the [Tern](https://github.com/stencil-hq/tern) terminal and as text in any other. It talks to local models and to OpenAI models on your ChatGPT plan.

![ferrite reading its own source to explain how compaction works](docs/chat.png)

> [!WARNING]
> The model runs shell commands without asking first, with everything your user account may do. A mistake can delete or change files. Use it where you can live with that.

## What it does

- **Local models** on any server that speaks the Anthropic Messages API. Tested with SGLang and Qwen4 35B.
- **OpenAI models** through [Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source). Usage counts toward your plan.
- **Shell commands**, with their output live in the chat. Esc stops a command and everything it started.
- **Reading files and folders**, in parts sized to the model's context. ferrite also knows where its own source is, so you can ask it about itself.
- **Compaction.** When a chat is 80% full, the model writes a note that replaces the older part. If a chat no longer fits at all, it is summarized in pieces and the last message is sent again.
- **Saved chats.** `/resume` lists them. Each gets a name from a model, which also shows on the tab, and an icon in Tern: GPT-6 Luna names chats with OpenAI models, and a local model names its own.
- **Suggested messages.** After a reply, the model guesses what you might say next; Tab takes the guess. Each guess is an extra request; `/suggest` turns them off.
- **Effort levels** that match what each model really has, plus `auto`, where the model first rates how hard the question is.

## Install

You need Rust 1.101 or newer. The chat looks best in Tern, but works in any modern terminal on macOS and Linux.

```sh
git clone https://github.com/lyc-aon/ferrite
cd ferrite
cargo build --release
ln -s "$PWD/target/release/ferrite" ~/.local/bin/ferrite   # or any folder on your PATH
```

## Use

```sh
ferrite                          # chat
ferrite --tui                    # chat drawn as text, even in Tern
ferrite "What does this do?"     # one answer
ferrite -c                       # go on with the last chat in this folder
ferrite --url http://HOST:PORT   # another model server
```

The model server defaults to `http://127.0.0.1:30000`. For OpenAI, type `/login` in the chat.

| Command | |
|---|---|
| `/model` | choose a model; so does ^L |
| `/effort` | how hard to think; ⇧⇥ moves to the next level |
| `/compact` | shorten a long chat now |
| `/suggest` | suggested messages on or off |
| `/new` | start over |
| `/resume` | go on with an earlier chat |
| `/rename NAME` | name this chat yourself |
| `/login`, `/logout` | your ChatGPT plan |
| `/help`, `/quit` | |

Esc stops a reply or a command.

Outside Tern, the chat fills the terminal and works with keys and the mouse:

| Key | |
|---|---|
| PgUp, PgDn, wheel | scroll |
| ^O | unfold all reasoning and output; a click unfolds one part |
| ⌥⏎ | new line, where the terminal does not pass on ⇧⏎ |
| ^Z | undo typing |
| ⇧ drag | select text, in most terminals |

## Good to know

- What the model reads, and what its commands print, goes to whichever model you picked.
- Your ChatGPT sign-in and your chats, including what the model read, are kept in `~/.config/ferrite`, readable only by you.

## Tests

```sh
cargo test
cargo clippy --all-targets -- -D warnings
```

They need no network access, model or account.

## License

[MIT](LICENSE). The list of icons comes from [Nerd Fonts](https://github.com/ryanoasis/nerd-fonts), also MIT.
