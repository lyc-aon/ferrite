# Contributing

Pull requests are welcome, above all for providers ferrite does not have yet. For anything else that is larger than a fix, open an issue first, so that you do not build something that does not fit. Ferrite tries to stay small.

## Set up

```sh
git clone https://github.com/lyc-aon/ferrite
cd ferrite
uv run ferrite
```

Before you open a pull request, run `uv run python scripts/check.py`. There is no CI, so say in the pull request that it passed. [AGENTS.md](AGENTS.md) says what must stay true whatever you change. Ferrite and other agents read it by themselves.

## Add a provider

Most services with an API key have OpenAI's Chat Completions API. For those you write one short file and name it in two others. [`opencode.py`](src/ferrite/backends/opencode.py) is a complete example.

**1. Give it a name** in `Provider`, in [`models.py`](src/ferrite/models.py). The first one is for files and commands, such as `ferrite login example`, the second for the user:

```python
EXAMPLE = "example", "Example AI"
```

**2. Describe it** in `src/ferrite/backends/example.py`:

```python
"""Example AI, with an API key. Link to its API documentation here."""

from ferrite.backends import completions
from ferrite.keys import KeyService
from ferrite.models import Effort, Json, Model, Provider


class Client(completions.Client):
    url = "https://api.example.com/v1"  # what comes before /chat/completions and /models
    service = KeyService(
        Provider.EXAMPLE,
        page="https://example.com/keys",  # where users get a key
        check=f"{url}/models",  # has to refuse a wrong key with 401 or 403
        variable="EXAMPLE_API_KEY",
    )

    def model(self, entry: Json) -> Model | None:
        """Makes sense of one entry of /models. `None` leaves it out."""
        return Model(
            Provider.EXAMPLE,
            entry["id"],
            entry["name"],
            entry["context_length"],
            (Effort.LOW, Effort.HIGH),
        )


TRAITS = completions.traits()
```

**3. List it** in [`backends/__init__.py`](src/ferrite/backends/__init__.py): the client in `KEYED` and its traits in `TRAITS`.

Login, `/model`, saved keys, retries, compaction and the help text then work by themselves.

### What to get right

- **Context length.** Ferrite compacts a chat by it. If `/models` does not say, look it up in the documentation rather than guess. `None` means unknown, and then nothing is compacted until the service complains.
- **Effort levels.** List only those the model really has, weakest first. `Effort.OFF` is sent as `none`. With a single level, ferrite does not mention effort in requests at all.
- **Earlier reasoning.** Many models work better, and some only work, if they get their reasoning back. Ferrite sends it as `reasoning_content`. If the service calls it something else, use `completions.traits(reasoning="…")`, or `None` if it refuses the field.
- **Caching.** Ferrite only ever adds to the end of a conversation, so that services can reuse what they have read. If yours wants to be told which chat a request belongs to, override `headers`.

### Services with another API

If it has the Anthropic Messages API, start from [`deepseek.py`](src/ferrite/backends/deepseek.py). For a format of its own you need a client, a function that writes a request, one that changes its effort, and a decoder that turns its events into those in `models.py`. [`service.py`](src/ferrite/backends/service.py) says what each has to do.

Browser sign-ins are in [`auth.py`](src/ferrite/auth.py), and take more work. Please open an issue before you start on one, with a link to what the provider says about using it from other apps.

## Test it

Many tests run once for every provider, so yours is covered as soon as it is listed. Add a test of your own for what is special about it, as in [`test_completions.py`](tests/test_completions.py). Tests never use the network or a real key.

Then try it with a real account, and say in the pull request which of these you did:

- sign in with a wrong key, then with the right one
- a task that needs several tools, such as reading two files and editing one
- each effort level
- a picture, if the models can see
- a second message, with cached tokens in the usage the service reports
- `/compact` in a longer chat, and going on after it
- switching to this provider in the middle of a chat with another model

**Never put a key, token or private chat into code, tests, screenshots or a pull request.**

## Speed and memory

`uv run python scripts/bench.py` measures ferrite itself, without a network or a model: starting, opening a very long chat, typing, streaming, a step of the agent and memory. If you change one of those, run it with `--save before.json` first and with `--against before.json` afterwards. Differences of up to 15% are noise.

## Style

Look at the code around yours. In short: simple code over options nobody asked for, types everywhere, and comments that say why. Commit messages say what changes for the user.
