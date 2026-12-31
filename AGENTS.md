# Working on ferrite

Ferrite is a small agent harness in Python: one asyncio loop, one context window, two interfaces (native in the Tern terminal, and text everywhere else). [How it works](README.md#how-it-works) lists what each file does. To add a provider, follow [CONTRIBUTING.md](CONTRIBUTING.md#add-a-provider).

## Check your work

```sh
uv run python scripts/check.py        # lint, format, types and tests, about 10 s
uv run python scripts/check.py --fix  # tidies imports and layout first
uv run pytest -n0 tests/test_window.py -k settings  # some of the tests; -s shows prints
```

- All of it has to pass before a commit. There is no CI.
- For a bug, write the test that fails first. Test what a user would notice, not private methods.
- Tests never use the network, a real key or the user's own files. `serve` in `tests/conftest.py` stands in for a model server.
- Drive the interfaces as a user does: `tests/test_window.py` types and clicks in Tern through `tests/fake_tern.py`, `tests/test_tui.py` does it in a text terminal.
- The stand-in for Tern draws nothing. If a change is about looks, also look at it in real Tern.
- For speed or memory, measure before and after with `scripts/bench.py --save` and `--against`. Up to 15% is noise.

## What must stay true

- **Requests only grow at the end.** Services reuse what they have read before, which is most of what a long chat costs. Never put anything that changes, such as the time, into the system prompt, the tools or earlier messages, and don't reorder them. `tests/test_prompt_cache.py` checks this.
- **Saved chats stay readable.** `sessions.py` only adds lines, and people resume chats from months ago. New fields need defaults, and old names have to keep loading.
- **Both interfaces can do the same.** What isn't about drawing goes in `app.py` or a file of its own, not into `tern/` or `tui/`.
- **Nothing blocks the loop.** Slow work goes to a thread or a process, or typing stutters.
- **Secrets stay put.** Keys and tokens never go into output, logs, errors, tests or what is sent to Tern. Ferrite's own files go through `store.py`.
- **Ferrite runs on Python 3.12 and newer**, whatever your own version is. The type checker assumes 3.12. After larger changes also run `uv run --isolated --python 3.12 pytest`.
- **`kernel.py` and `browser.py` run on the project's Python**, so they use only the standard library (and Playwright, if it is there) and what Python 3.8 knows.
- **Every word for the model is paid for in each request.** Keep tool descriptions and the system prompt short.

## Where things go

- **A tool** is a class in `tools.py`, listed in `ACTIONS`. Its docstring is what the model is told, its fields are the arguments.
- **A command** is in `COMMANDS` in `completion.py`, and in `App.submit` in `app.py`.
- **A setting** is a field of `Settings` in `preferences.py`, with a row in `App._preferences`.
- If users will notice the change, update the README too, and add a line under "Unreleased" in `CHANGELOG.md`.

## Release

`main` is where work goes, `stable` is what users install. `uv run python scripts/release.py 0.4.0` checks everything, writes the version, tags it, moves `stable` and pushes. Only do that when the maintainer asks for a release. A fix is `0.3.1`, something new is `0.4.0`.

## Keep it small

- Take the simplest thing that works. No options, layers or fallbacks for what might come up one day.
- When something is replaced, change all its callers and delete the old way.
- Subagents and skills are left out on purpose: ferrite does its work in one context window. Ask before you add those, a dependency, or anything else large.
- Comments and commit messages are plain English and say why, or what changes for the user.

An open ferrite keeps running the old code until it is restarted.
