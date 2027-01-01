# What is new

`uv tool upgrade ferrite` gets you the latest version, `ferrite --version` says which one you have.

## Unreleased

## 0.4.1 · 2026-12-31

- **Fixed: Claude chats got stuck on “400 Bad Request … `is_error` is true”** after a tool failed but had already made pictures. Stuck chats work again once you restart ferrite.

## 0.4.0 · 2026-12-31

- **Fixed: "Cut off at the length limit".** Replies may now be as long as the model allows, 128,000 tokens with current Claude models instead of 16,384. If one still gets too long, ferrite goes on by itself in smaller steps.
- **Profiles.** `ferrite --profile tester` starts it in a role you wrote, with settings, tools and chats of its own.
- **For other programs:** `ferrite --json` works without a window, and `FERRITE_BROWSER` lets it use a browser that is already running.

## 0.3.0 · 2026-12-30

- **Versions.** The install command now gets the last release instead of whatever was pushed last. If you installed ferrite before this, run the command in the [README](README.md#install) once more to switch.
- **Fixed: ferrite did not start on Python 3.12 and 3.13** if you installed or upgraded it on December 30.
- **Providers:** DeepSeek and OpenCode Go with an API key. Adding another one now takes [one short file](CONTRIBUTING.md#add-a-provider).
- **Questions.** The model can ask you things in a form, and goes on with your answers.
- **To-do list.** For longer work, the model keeps one that you can follow.
- **Steer at any time.** Commands and messages work while tools run. A shell command goes on in the background if your message cannot wait.
- **Rewind.** Press Esc twice to edit an earlier message in a new chat.
- **From the shell:** pipe text into a question, and use `ferrite -c "…"` to go on with the last chat.
- **`/usage`** shows what is left of your plans, and `/compact …` takes a wish for what to keep.
- **Cheaper long chats.** Claude and ChatGPT plans reuse what they have already read, also for compaction.
- **A browser for the model**, from its Python session.
- The list of chats opens three times faster, and long chats take less memory.
