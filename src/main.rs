mod anthropic;
mod app;
mod auth;
mod backend;
mod chat;
mod compact;
mod composer;
mod naming;
mod responses;
mod resume;
mod session;
mod shell;
mod sse;
mod store;
mod suggest;
mod tern;
mod tools;
mod tui;

use anyhow::{Context, Result, bail};
use app::{App, Start};
use backend::{Backends, Event, Settings};
use chat::{Chat, Input, Phase};
use std::cell::RefCell;
use std::io::Write;
use std::time::Duration;

const DEFAULT_URL: &str = "http://127.0.0.1:30000";
const SETTINGS: &str = "settings.json";
const OPENAI_API: &str = "https://api.openai.com/v1";
const OPENAI_ISSUER: &str = "https://auth.openai.com";

const HELP: &str = "\
ferrite: chat with a model, in Tern or any other terminal

Uses an Anthropic-compatible model server, and OpenAI on your ChatGPT plan
once you type /login in the chat.

usage: ferrite [options] [prompt...]

Without a prompt, opens a chat. With one, prints the reply and exits.

options:
  -c, --continue   go on with the last chat in this folder
  -r, --resume     pick an earlier chat to go on with
  --url URL        server address [FERRITE_URL, default http://127.0.0.1:30000]
  --model ID       model [FERRITE_MODEL, default: the last one picked]
  --system TEXT    system prompt, instead of ferrite's own
  --effort LEVEL   how hard to think: auto, off, low, medium, high (default),
                   xhigh or max, as far as the model has them
  --tui            draw the chat as text, even in Tern
  -h, --help       show this help

FERRITE_API_KEY is sent as x-api-key when set.

To reach a model server on another machine:
  ssh -fN -L 30000:127.0.0.1:30000 HOST";

struct Options {
    start: Start,
    url: Option<String>,
    model: Option<String>,
    system: Option<String>,
    effort: Option<String>,
    tui: bool,
    prompt: String,
}

/// `None` means help was requested.
fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Option<Options>> {
    let env = |name| std::env::var(name).ok().filter(|value| !value.is_empty());
    let mut options = Options {
        start: Start::New,
        url: env("FERRITE_URL"),
        model: env("FERRITE_MODEL"),
        system: None,
        effort: None,
        tui: false,
        prompt: String::new(),
    };
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "-c" | "--continue" => options.start = Start::Continue,
            "-r" | "--resume" => options.start = Start::Resume,
            "--url" => options.url = Some(value()?),
            "--model" => options.model = Some(value()?),
            "--system" => options.system = Some(value()?),
            "--effort" => options.effort = Some(value()?),
            "--tui" => options.tui = true,
            "-h" | "--help" => return Ok(None),
            flag if flag.starts_with('-') => bail!("unknown option {flag} (see --help)"),
            _ => {
                options.prompt = arg;
                for word in args.by_ref() {
                    options.prompt.push(' ');
                    options.prompt.push_str(&word);
                }
            }
        }
    }
    Ok(Some(options))
}

fn main() -> Result<()> {
    let Some(options) = parse_args(std::env::args().skip(1))? else {
        println!("{HELP}");
        return Ok(());
    };
    // The chat's own loop blocks on the terminal, so replies need a thread.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()?;
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .build()?;
    let (api, issuer) = openai_urls();
    let auth = auth::Auth::new(http.clone(), issuer, store::path("chatgpt.json")?);
    let backends = Backends {
        server: anthropic::Client::new(
            http.clone(),
            options.url.as_deref().unwrap_or(DEFAULT_URL),
            std::env::var("FERRITE_API_KEY").ok(),
        ),
        chatgpt: responses::Client::new(http, api, auth),
    };
    let mut settings: Settings = store::read(&store::path(SETTINGS)?)?;
    if options.url.is_some() {
        // Naming a server means wanting its models, not the last one used.
        settings.model = None;
    }

    let mut chat = Chat::new();
    chat.system = options.system;
    if !options.prompt.is_empty() {
        return runtime.block_on(async {
            let catalog = backends.catalog().await;
            chat.model = Some(catalog.choose(options.model.as_deref(), &settings)?);
            if let Some(effort) = &options.effort {
                chat.set_effort(effort)?;
            }
            tokio::select! {
                result = print_reply(&backends, chat, options.prompt) => result,
                // Ends commands too, which do not hear Ctrl+C themselves.
                _ = tokio::signal::ctrl_c() => bail!("stopped"),
            }
        });
    }
    if let Some(effort) = &options.effort {
        chat.set_effort(effort)?;
    }
    let window = if options.tui {
        None
    } else {
        tern::Window::open()?
    };
    let app = |waker| {
        let (model, start) = (options.model, options.start);
        App::new(&runtime, backends, chat, model, settings, start, waker)
    };
    if let Some(window) = window {
        let app = app(window.waker());
        window.run(app)
    } else if tern_sdk::term::is_tty() {
        let screen = tui::Screen::open()?;
        let app = app(screen.waker());
        screen.run(app)
    } else {
        bail!("the chat needs a terminal; `ferrite \"a question\"` works anywhere");
    }
}

fn system_prompt() -> String {
    let folder = std::env::current_dir().unwrap_or_default();
    format!(
        "You are ferrite, an agent harness in the user's terminal. You can read files and \
         folders, and run bash commands. Look things up instead of guessing: search with \
         grep, then read what you need. Commands run at once, without the user being asked, \
         so only delete, overwrite, install, publish or send things when the user wants \
         that.\n\n\
         Working directory: {}\n\
         Your own source code: {} (start with src/main.rs)",
        folder.display(),
        env!("CARGO_MANIFEST_DIR"),
    )
}

/// OpenAI's API and sign-in addresses. Debug builds can use a stand-in.
fn openai_urls() -> (String, String) {
    if cfg!(debug_assertions)
        && let Ok(url) = std::env::var("FERRITE_OPENAI_URL")
    {
        return (format!("{url}/v1"), url);
    }
    (OPENAI_API.to_owned(), OPENAI_ISSUER.to_owned())
}

/// Answers one prompt on stdout, using tools as needed.
async fn print_reply(backends: &Backends, mut chat: Chat, prompt: String) -> Result<()> {
    let mut out = std::io::stdout().lock();
    let mut input = Input::Prompt(prompt);
    loop {
        if chat.is_full(&input)
            && let Ok((compact, until)) = chat.compact(false)
        {
            chat.compacted(&compact.run(backends).await?, until);
        }
        let (mut stream, _) = chat.ask(input)?.send(backends).await?;
        while chat.is_live() && chat.pending_calls().is_none() {
            let event = stream.next().await?;
            if let Event::Answer(text) = &event {
                out.write_all(text.as_bytes())?;
                out.flush()?;
            }
            chat.receive(Ok(event));
        }
        let last = chat.turns.last();
        if last.is_some_and(|turn| !turn.answer.is_empty()) {
            writeln!(out)?;
        }
        if last.map(|turn| &turn.phase) == Some(&Phase::CutOff) {
            bail!("the reply was cut off at the length limit");
        }
        let (Some(calls), Some(model)) = (chat.pending_calls(), &chat.model) else {
            return Ok(());
        };
        let (calls, model) = (calls.to_vec(), model.clone());
        let chat = RefCell::new(&mut chat);
        tools::run(&calls, &model, |index, report| {
            chat.borrow_mut().called(index, report);
        })
        .await;
        input = Input::Results;
    }
}
