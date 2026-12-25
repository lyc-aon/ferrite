//! The chat window, drawn natively by Tern: this describes the transcript and
//! composer as a tree, and Tern does layout, Markdown, folding and motion.
//!
//! The `omp.*` roles name parts Tern's chat styles know, so the window looks
//! like omp's and follows the user's chat settings (style, width, folding).

use crate::auth::SignedIn;
use crate::backend::{Backends, Call, Catalog, Effort, Event, Provider, Settings, TooLong};
use crate::chat::{Chat, Compaction, Input as ChatInput, Phase, Seen, Step, Turn};
use crate::compact::Compact;
use crate::composer::Composer;
use crate::responses::USAGE_URL;
use crate::resume::{self, Outcome, Resume};
use crate::session::{self, Session as Saved};
use crate::tools::{self, Report};
use crate::{SETTINGS, naming, store, suggest};
use anyhow::Result;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use tern_sdk::ui::{
    self, Align, Anchor, Gap, Icon, MeterMark, MeterStyle, OverlaySize, Side, SpinnerStyle, Status,
    TargetKind, Thresholds, Tone, ToolPreview, View,
};
use tern_sdk::wire::{Edit, feature};
use tern_sdk::{Font, Input, Key, Node, Options, Session, SurfaceOptions, Waker, nodes};
use tokio::runtime::Runtime;
use tokio::task::AbortHandle;

const EDITOR: &str = "dock.stack.composer.line.editor";
const PICKER_LIST: &str = "layer.picker.list";
const MODEL_CHIP: &str = "dock.stack.composer.bar.model";
const HELP: &str = "**/model** choose a model · **/login** use your ChatGPT plan · **/logout**\n\n\
    **/new** new conversation · **/resume** go on with an earlier one · **/rename** name this one · **/compact** shorten a long one\n\n\
    **/effort** how hard to think · **/suggest** suggestions on or off · **/quit** exit\n\n\
    **⇧⇥** next effort level · **⇧⏎** new line · **↑** earlier messages · **esc** stop a reply";

/// Which chat to start with.
pub enum Start {
    New,
    /// The last one in this folder.
    Continue,
    /// One the user picks.
    Resume,
}

#[derive(Clone)]
pub enum Msg {
    Edit(Edit),
    Undo,
    Send(String),
    Focus,
    CycleEffort,
    TogglePicker,
    ClosePicker,
    /// A row of the model picker.
    Pick(usize),
    /// In the list of earlier chats.
    Resume(resume::Do),
    /// The composer's buttons.
    SendDraft,
    Stop,
}

struct App<'a> {
    runtime: &'a Runtime,
    backends: Arc<Backends>,
    chat: Chat,
    catalog: Catalog,
    /// The catalog on its way.
    loading: Option<AbortHandle>,
    /// The model named on the command line, until it has been looked up.
    wanted: Option<String>,
    settings: Settings,
    /// The ChatGPT account signed in to.
    account: Option<String>,
    /// The open model picker's marked row.
    picker: Option<usize>,
    /// Where the chat is saved.
    saved: Saved,
    /// Saving failed, and the user knows.
    unsaved: bool,
    /// The open list of earlier chats.
    resume: Option<Resume>,
    /// The chat's name on its way.
    naming: Option<AbortHandle>,
    /// What the tab says.
    tab: Option<String>,
    /// A guess at the next message, offered while the composer is empty.
    suggestion: Option<String>,
    /// The guess on its way.
    suggesting: Option<AbortHandle>,
    /// A sign-in waiting for the browser.
    login: Option<AbortHandle>,
    jobs: Receiver<Job>,
    job_sender: Sender<Job>,
    composer: Composer,
    /// Shown above the composer until the next message.
    notice: Option<String>,
    reply: Option<Reply>,
    compacting: Option<Compacting>,
    /// The tool calls of the live turn, while they run.
    calling: Option<AbortHandle>,
    /// The last message was sent again after a compaction made room for it.
    resent: bool,
    waker: Waker,
    /// Finished turns as rendered. Clones share their content, so Tern's diff
    /// skips them however long the conversation gets.
    finished: Vec<Node<Msg>>,
    /// What `finished` holds.
    drawn: Seen,
}

/// Something that finished in the background.
enum Job {
    Catalog(Catalog, Option<String>),
    /// The address to sign in at.
    LoginUrl(String),
    Login(Result<SignedIn>),
    Logout(Result<bool>),
    Suggested(Option<String>),
    Named(Option<naming::Label>),
    /// News of one of the live turn's tool calls.
    Called(usize, Report),
    /// The note that replaces the older part of the chat.
    Compacted(Result<String>),
}

/// A compaction on its way. Dropping it stops it.
struct Compacting {
    /// The first turn it keeps.
    until: usize,
    /// What to go on with afterwards.
    next: Option<ChatInput>,
    task: AbortHandle,
}

impl Drop for Compacting {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// A reply arriving in the background. Dropping it closes the connection,
/// which makes the server stop generating.
struct Reply {
    updates: Receiver<Update>,
    task: AbortHandle,
}

enum Update {
    Picked(Effort),
    Event(Result<Event>),
}

impl Drop for Reply {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Runs the chat until the user quits. Returns `false` if this is not Tern.
pub fn run(
    runtime: &Runtime,
    backends: Backends,
    chat: Chat,
    wanted: Option<String>,
    settings: Settings,
    start: Start,
) -> Result<bool> {
    let options = Options::new()
        .app("ferrite")
        .version(env!("CARGO_PKG_VERSION"))
        .feature(feature::EDIT)
        .feature(feature::UNDO)
        .feature(feature::SEND);
    let Some(mut session) = Session::<Msg>::connect(options)? else {
        return Ok(false);
    };
    let surface = session.open(
        SurfaceOptions::inline()
            .title("ferrite")
            .chat(true)
            .font(Font::Sans),
    )?;
    let (job_sender, jobs) = mpsc::channel();
    let mut app = App {
        runtime,
        backends: Arc::new(backends),
        chat,
        catalog: Catalog::default(),
        loading: None,
        wanted,
        settings,
        account: None,
        picker: None,
        saved: Saved::default(),
        unsaved: false,
        resume: None,
        naming: None,
        tab: None,
        suggestion: None,
        suggesting: None,
        login: None,
        jobs,
        job_sender,
        composer: Composer::default(),
        notice: None,
        reply: None,
        compacting: None,
        calling: None,
        resent: false,
        waker: session.waker().expect("a real terminal has a waker"),
        finished: Vec::new(),
        drawn: Seen::default(),
    };
    match start {
        Start::New => {}
        Start::Continue => app.continue_last(),
        Start::Resume => app.open_resume(),
    }
    app.load_catalog();
    session.render(surface, app.view())?;
    session.focus(surface, Some(EDITOR))?;
    loop {
        let input = session.next(None)?;
        app.receive();
        app.finish_jobs();
        match input {
            Some(Input::Key(key)) => {
                if !app.key(&key) {
                    break;
                }
            }
            Some(Input::Msg(msg, _)) => match msg {
                Msg::Edit(edit) => app.composer.edit(&edit),
                Msg::Undo => app.composer.undo(),
                Msg::Focus => session.focus(surface, Some(EDITOR))?,
                Msg::CycleEffort => app.chat.cycle_effort(),
                Msg::TogglePicker => match app.picker {
                    Some(_) => app.picker = None,
                    None => app.open_picker(),
                },
                Msg::ClosePicker => app.picker = None,
                Msg::Pick(row) => app.pick(row),
                Msg::Resume(action) => {
                    let outcome = app.resume.as_mut().map(|resume| resume.act(action));
                    app.resumed(outcome);
                }
                Msg::Stop => app.stop(),
                Msg::SendDraft => {
                    if !app.send_draft() {
                        break;
                    }
                }
                Msg::Send(text) => {
                    app.composer.remember(text.clone());
                    if !app.submit(text) {
                        break;
                    }
                }
            },
            Some(Input::Event(_) | Input::Clipboard(_)) => continue,
            None => {}
        }
        app.save();
        session.render(surface, app.view())?;
        if let Some(title) = app.tab_title() {
            session.write_raw(title.as_bytes())?;
        }
    }
    app.stop();
    app.save();
    // Gives the tab back to the shell.
    session.write_raw(b"\x1b]0;\x07")?;
    session.close()?;
    Ok(true)
}

impl App<'_> {
    /// Applies whatever the model sent since the last call.
    fn receive(&mut self) {
        let Some(reply) = &self.reply else { return };
        while let Ok(update) = reply.updates.try_recv() {
            match update {
                Update::Picked(effort) => self.chat.picked(effort),
                Update::Event(Err(error)) if error.is::<TooLong>() && !self.resent => {
                    // Make room and try again, if there is anything to shorten.
                    match self.chat.compact(true) {
                        Ok(plan) => {
                            let prompt = self.chat.take_back();
                            self.reply = None;
                            self.resent = true;
                            return self.compact(plan, prompt);
                        }
                        Err(_) => self.chat.receive(Err(error)),
                    }
                }
                Update::Event(event) => self.chat.receive(event),
            }
        }
        if let (Some(calls), Some(model)) = (self.chat.pending_calls(), &self.chat.model) {
            let (calls, model) = (calls.to_vec(), model.clone());
            self.reply = None;
            self.resent = false;
            let sender = self.job_sender.clone();
            let waker = self.waker.clone();
            let task = self.runtime.spawn(async move {
                tools::run(&calls, &model, |index, report| {
                    if sender.send(Job::Called(index, report)).is_ok() {
                        waker.wake();
                    }
                })
                .await;
            });
            self.calling = Some(task.abort_handle());
        } else if !self.chat.is_live() {
            self.reply = None;
            if self.chat.is_full(&ChatInput::Results)
                && let Ok(plan) = self.chat.compact(false)
            {
                self.compact(plan, None);
            } else {
                self.follow_up();
            }
        }
    }

    /// Uses the pause after a reply.
    fn follow_up(&mut self) {
        self.suggest();
        self.name();
    }

    /// Asks for a name for the chat, or whether the one it has still fits.
    fn name(&mut self) {
        let prompts = session::prompts(&self.chat.turns);
        let done = self
            .chat
            .turns
            .last()
            .is_some_and(|turn| turn.phase == Phase::Done);
        if done && self.naming.is_none() && self.saved.wants_name(prompts) {
            self.ask_name();
        }
    }

    fn ask_name(&mut self) {
        let Some(current) = &self.chat.model else {
            return;
        };
        let model = naming::model(current, &self.catalog.models);
        let name = self.saved.name.as_deref();
        if let Some(body) = naming::request(model, &self.chat.digest(), name, self.saved.own_name) {
            let named = |reply: Option<String>| Job::Named(reply.and_then(|r| naming::parse(&r)));
            self.naming = Some(self.ask_aside(model.provider, body, named));
        }
    }

    /// Asks the model what the user might say next.
    fn suggest(&mut self) {
        if self.settings.suggests() && self.composer.text().is_empty() {
            self.suggesting = self.chat.aside(&suggest::prompt()).map(|(provider, body)| {
                self.ask_aside(provider, body, |reply| {
                    Job::Suggested(reply.and_then(|reply| suggest::parse(&reply)))
                })
            });
        }
    }

    /// Asks for something the user did not ask for.
    fn ask_aside(
        &self,
        provider: Provider,
        body: serde_json::Value,
        done: fn(Option<String>) -> Job,
    ) -> AbortHandle {
        let backends = self.backends.clone();
        self.spawn(async move {
            // So nobody needs to hear that it failed.
            let reply = async { backends.stream(provider, &body).await?.text().await }.await;
            done(reply.ok().map(|(text, _)| text))
        })
    }

    /// Gives the chat the user's own name for it.
    fn rename(&mut self, name: &str) {
        let Some(name) = naming::clean(name) else {
            self.notice = Some("Write the name after it, as in **/rename Porto trip**".to_owned());
            return;
        };
        if let Some(naming) = self.naming.take() {
            naming.abort();
        }
        if let Err(error) = self.saved.set_name(name, true) {
            self.not_saved(&error);
        }
        // For the icon.
        self.ask_name();
    }

    /// The bytes that put the chat's name on the tab, if it says something
    /// else.
    fn tab_title(&mut self) -> Option<String> {
        let name = self.saved.name.as_deref().unwrap_or("ferrite");
        if self.tab.as_deref() == Some(name) {
            return None;
        }
        self.tab = Some(name.to_owned());
        Some(format!("\x1b]0;{name}\x07"))
    }

    fn save(&mut self) {
        if !self.unsaved
            && let Err(error) = self.saved.save(&self.chat)
        {
            self.not_saved(&error);
        }
    }

    fn not_saved(&mut self, error: &anyhow::Error) {
        self.unsaved = true;
        self.notice = Some(format!("This chat is not being saved: {error:#}"));
    }

    /// Leaves the chat, which stays on disk, for an empty one.
    fn leave_chat(&mut self) {
        self.stop();
        self.save();
        self.drop_suggestion();
        if let Some(naming) = self.naming.take() {
            naming.abort();
        }
        self.saved = Saved::default();
        self.unsaved = false;
        self.chat.clear();
        self.finished.clear();
        self.drawn = Seen::default();
    }

    fn open_resume(&mut self) {
        match Resume::new(self.saved.path()) {
            Ok(resume) => self.resume = Some(resume),
            Err(error) => self.notice = Some(format!("Could not list the chats: {error:#}")),
        }
    }

    fn resumed(&mut self, outcome: Option<Result<Outcome>>) {
        match outcome {
            None | Some(Ok(Outcome::Stay)) => {}
            Some(Ok(Outcome::Close)) => self.resume = None,
            Some(Ok(Outcome::Open(path))) => {
                self.resume = None;
                if self.saved.path() != Some(&path) {
                    self.open_chat(&path);
                }
            }
            Some(Err(error)) => {
                self.resume = None;
                self.notice = Some(format!("Could not do that: {error:#}"));
            }
        }
    }

    fn continue_last(&mut self) {
        let folder = std::env::current_dir().ok();
        let chats = session::list().unwrap_or_default();
        match chats
            .iter()
            .find(|chat| Some(&chat.folder) == folder.as_ref())
        {
            Some(chat) => self.open_chat(&chat.path),
            None => self.notice = Some("There is no earlier chat in this folder.".to_owned()),
        }
    }

    /// Goes on with a saved chat, in its folder and with its model.
    fn open_chat(&mut self, path: &Path) {
        let loaded = match session::open(path) {
            Ok(loaded) => loaded,
            Err(error) => {
                self.notice = Some(format!("Could not open the chat: {error:#}"));
                return;
            }
        };
        self.leave_chat();
        self.notice = None;
        if std::env::current_dir().ok().as_ref() != Some(&loaded.folder) {
            let folder = resume::short_path(&loaded.folder);
            self.notice = Some(match std::env::set_current_dir(&loaded.folder) {
                Ok(()) => format!("Now working in {folder}, where this chat was."),
                Err(_) => format!("This chat was in {folder}, which is gone."),
            });
        }
        if let Some((provider, id)) = loaded.model() {
            let mut models = self.catalog.models.iter();
            let model = models.find(|model| model.provider == *provider && model.id == *id);
            if let Some(model) = model {
                self.chat.model = Some(model.clone());
            } else if self.chat.model.is_none() && self.wanted.is_none() {
                // The models are still loading. Only for this run.
                self.settings.model = Some((*provider, id.clone()));
            }
        }
        self.saved = loaded.session;
        self.chat
            .restore(loaded.turns, loaded.compactions, loaded.used);
        self.suggest();
    }

    fn drop_suggestion(&mut self) {
        self.suggestion = None;
        if let Some(suggesting) = self.suggesting.take() {
            suggesting.abort();
        }
    }

    /// The guess to show now.
    fn shown_suggestion(&self) -> Option<&str> {
        let shown = self.composer.text().is_empty() && !self.is_busy();
        self.suggestion.as_deref().filter(|_| shown)
    }

    /// Whether a reply or a compaction is on its way.
    fn is_busy(&self) -> bool {
        self.chat.is_live() || self.compacting.is_some()
    }

    /// Starts a compaction; `next` is sent once it is done.
    fn compact(&mut self, (compact, until): (Compact, usize), next: Option<ChatInput>) {
        let backends = self.backends.clone();
        self.compacting = Some(Compacting {
            until,
            next,
            task: self.spawn(async move { Job::Compacted(compact.run(&backends).await) }),
        });
    }

    fn finish_compacting(&mut self, result: Result<String>) {
        // Nothing here means it was stopped just as it finished.
        let Some(mut done) = self.compacting.take() else {
            return;
        };
        let next = done.next.take();
        match result {
            Ok(note) => self.chat.compacted(&note, done.until),
            Err(error) => {
                self.notice = Some(format!("Could not compact the chat: {error:#}"));
                if self.resent {
                    // It is known not to fit.
                    return self.give_back(next);
                }
            }
        }
        match next {
            Some(input) => self.send(input),
            None => self.follow_up(),
        }
    }

    /// Returns an unsent message to the composer, unless a new one is there.
    /// The history has it too.
    fn give_back(&mut self, input: Option<ChatInput>) {
        if let Some(ChatInput::Prompt(prompt)) = input
            && self.composer.text().is_empty()
        {
            self.composer.insert(&prompt);
        }
    }

    /// Runs `work` in the background; `finish_jobs` gets what it returns.
    fn spawn(&self, work: impl Future<Output = Job> + Send + 'static) -> AbortHandle {
        let sender = self.job_sender.clone();
        let waker = self.waker.clone();
        let task = self.runtime.spawn(async move {
            if sender.send(work.await).is_ok() {
                waker.wake();
            }
        });
        task.abort_handle()
    }

    fn finish_jobs(&mut self) {
        while let Ok(job) = self.jobs.try_recv() {
            match job {
                Job::Catalog(catalog, account) => self.use_catalog(catalog, account),
                Job::LoginUrl(url) => {
                    self.notice = Some(format!(
                        "Continue in your browser. If it did not open: [sign in here]({url}) · **esc** cancel"
                    ));
                }
                Job::Login(result) => {
                    self.login = None;
                    let notice = match result {
                        Ok(SignedIn { email, first }) => {
                            self.load_catalog();
                            self.open_picker();
                            let hello = if first { "Now using" } else { "Using" };
                            format!(
                                "{hello} your ChatGPT plan as {email}. ferrite counts toward its \
                                 limits: [manage usage]({USAGE_URL})"
                            )
                        }
                        Err(error) => format!("Could not sign in: {error:#}"),
                    };
                    self.notice = Some(notice);
                }
                Job::Suggested(guess) => {
                    // Nothing here means the user was faster.
                    if self.suggesting.take().is_some() {
                        self.suggestion = guess;
                    }
                }
                Job::Named(label) => {
                    let own = self.saved.own_name;
                    if self.naming.take().is_some()
                        && let Some(label) = label
                        && let Some(name) = label.name(self.saved.name.as_deref(), own)
                        && let Err(error) = self.saved.set_name(name, own)
                    {
                        self.not_saved(&error);
                    }
                }
                Job::Called(index, report) => {
                    // Nothing here means it was stopped just now.
                    if self.calling.is_none() {
                        continue;
                    }
                    self.chat.called(index, report);
                    if !self.chat.is_live() {
                        self.calling = None;
                        self.go_on(ChatInput::Results);
                    }
                }
                Job::Compacted(result) => self.finish_compacting(result),
                Job::Logout(result) => {
                    let done = result.is_ok();
                    self.notice = Some(match result {
                        Ok(true) => "Signed out of ChatGPT.".to_owned(),
                        Ok(false) => "Signed out here, but OpenAI did not confirm. You can remove \
                                      ferrite in ChatGPT under Settings, Security."
                            .to_owned(),
                        Err(error) => format!("Could not sign out: {error:#}"),
                    });
                    if done {
                        let model = self.chat.model.take();
                        self.chat.model = model.filter(|m| m.provider != Provider::ChatGpt);
                        self.load_catalog();
                    }
                }
            }
        }
    }

    fn load_catalog(&mut self) {
        if let Some(outdated) = self.loading.take() {
            outdated.abort();
        }
        let backends = self.backends.clone();
        self.loading = Some(self.spawn(async move {
            let mut catalog = backends.catalog().await;
            // Listing models can end an expired sign-in, so ask afterwards.
            let account = backends.chatgpt.auth.email().unwrap_or_else(|error| {
                catalog.problems.push(format!("{error:#}"));
                None
            });
            Job::Catalog(catalog, account)
        }));
    }

    fn use_catalog(&mut self, catalog: Catalog, account: Option<String>) {
        // The marked row may have moved.
        let marked = self.picker.and_then(|row| self.catalog.models.get(row));
        let marked = marked.or(self.chat.model.as_ref());
        let marked = marked.map(|model| (model.provider, model.id.clone()));
        self.loading = None;
        self.account = account;
        self.catalog = catalog;
        if self.picker.is_some() {
            self.picker = Some(marked.map_or(0, |(provider, id)| self.row_of(provider, &id)));
        }
        if self.chat.model.is_none() {
            match self.catalog.choose(self.wanted.as_deref(), &self.settings) {
                Ok(model) => self.chat.model = Some(model),
                // While signing in, the notice says how to go on.
                Err(_) if self.login.is_some() => {}
                Err(error) => {
                    self.notice = Some(format!(
                        "No model yet: {error:#}\n\n**/model** try again · **/login** use ChatGPT"
                    ));
                }
            }
            self.wanted = None;
        }
    }

    fn sign_in(&mut self, other: bool) {
        if let Some(login) = self.login.take() {
            login.abort();
        }
        let backends = self.backends.clone();
        let sender = self.job_sender.clone();
        let waker = self.waker.clone();
        self.login = Some(self.spawn(async move {
            let open = |url: &str| {
                if sender.send(Job::LoginUrl(url.to_owned())).is_ok() {
                    waker.wake();
                }
                open_browser(url);
            };
            Job::Login(backends.chatgpt.auth.sign_in(other, open).await)
        }));
    }

    fn sign_out(&self) {
        let backends = self.backends.clone();
        self.spawn(async move { Job::Logout(backends.chatgpt.auth.sign_out().await) });
    }

    /// Opens the model picker, and looks for new models meanwhile.
    fn open_picker(&mut self) {
        self.notice = None;
        let model = self.chat.model.as_ref();
        self.picker = Some(model.map_or(0, |model| self.row_of(model.provider, &model.id)));
        if self.loading.is_none() {
            self.load_catalog();
        }
    }

    fn row_of(&self, provider: Provider, id: &str) -> usize {
        let mut models = self.catalog.models.iter();
        let row = models.position(|model| model.provider == provider && model.id == id);
        row.unwrap_or(0)
    }

    /// The picker's rows: the models, then signing in if that would add more.
    fn rows(&self) -> usize {
        self.catalog.models.len() + usize::from(self.account.is_none())
    }

    fn pick(&mut self, row: usize) {
        self.picker = None;
        let Some(model) = self.catalog.models.get(row).cloned() else {
            if row < self.rows() {
                self.sign_in(false);
            }
            return;
        };
        let last = Some((model.provider, model.id.clone()));
        self.chat.model = Some(model);
        self.remember(|settings| settings.model = last.clone());
    }

    /// Turns suggestions on or off.
    fn toggle_suggestions(&mut self) {
        let on = !self.settings.suggests();
        self.notice = Some(if on {
            "Suggestions are on: a guess at your next message after each reply. **⇥** takes it."
                .to_owned()
        } else {
            "Suggestions are off.".to_owned()
        });
        self.remember(|settings| settings.suggest = Some(on));
        if on {
            self.suggest();
        }
    }

    /// Changes the settings, here and for the next time.
    fn remember(&mut self, change: impl Fn(&mut Settings)) {
        change(&mut self.settings);
        // This run may have started with others than those saved.
        let saved = store::path(SETTINGS).and_then(|path| {
            let mut saved = store::read(&path)?;
            change(&mut saved);
            store::write(&path, &saved)
        });
        if let Err(error) = saved {
            self.notice = Some(format!("Could not save the settings: {error:#}"));
        }
    }

    /// Handles a key while the picker is open. Returns whether it was for it.
    fn picker_key(&mut self, key: &Key) -> bool {
        let Some(row) = self.picker else { return false };
        let rows = self.rows();
        if key.is("up") {
            self.picker = Some(row.checked_sub(1).unwrap_or(rows.saturating_sub(1)));
        } else if key.is("down") {
            self.picker = Some(if row + 1 < rows { row + 1 } else { 0 });
        } else if key.is("enter") {
            self.pick(row);
        } else {
            // Anything else goes on with the message.
            self.picker = None;
            return key.is("escape") || key.is("ctrl+c");
        }
        true
    }

    /// Handles a key. Returns `false` to quit.
    fn key(&mut self, key: &Key) -> bool {
        if let Some(resume) = &mut self.resume {
            let outcome = resume.key(key);
            self.resumed(Some(outcome));
            return true;
        }
        if self.picker_key(key) {
            return true;
        }
        if key.is("tab") || key.is("right") {
            // Into the composer, to be sent or changed.
            if let Some(suggestion) = self.shown_suggestion().map(str::to_owned) {
                self.composer.insert(&suggestion);
                return true;
            }
        }
        let busy = self.is_busy();
        let empty = self.composer.text().is_empty();
        if key.is("enter") {
            return self.send_draft();
        } else if key.is("shift+tab") {
            self.chat.cycle_effort();
        } else if busy && (key.is("escape") || key.is("ctrl+c")) {
            self.stop();
        } else if key.is("escape")
            && let Some(login) = self.login.take()
        {
            login.abort();
            self.notice = None;
        } else if key.is("ctrl+c") && !empty {
            self.composer.clear();
        } else if empty && (key.is("ctrl+c") || key.is("ctrl+d")) {
            return false;
        } else {
            self.composer.key(key);
        }
        true
    }

    fn stop(&mut self) {
        let calling = self.calling.take();
        if let Some(calling) = &calling {
            calling.abort();
        }
        if self.reply.take().is_some() || calling.is_some() {
            self.chat.stop();
        }
        if let Some(mut stopped) = self.compacting.take() {
            self.give_back(stopped.next.take());
        }
    }

    /// Submits the draft. During a reply it stays put, ready to send
    /// afterwards; a compaction takes it along. Returns `false` to quit.
    fn send_draft(&mut self) -> bool {
        let text = self.composer.text().trim();
        if self.chat.is_live() || text.is_empty() {
            return true;
        }
        if let Some(compacting) = &mut self.compacting {
            if compacting.next.is_none() && !text.starts_with('/') {
                compacting.next = Some(ChatInput::Prompt(text.to_owned()));
                self.resent = false;
                self.composer.take();
            }
            return true;
        }
        let text = self.composer.take();
        self.submit(text)
    }

    /// Runs a command or sends a message. Returns `false` to quit.
    fn submit(&mut self, text: String) -> bool {
        let text = text.trim();
        self.notice = None;
        self.drop_suggestion();
        match text.split_once(' ').unwrap_or((text, "")) {
            ("/quit" | "/exit", "") => return false,
            ("/help", "") => self.notice = Some(HELP.to_owned()),
            ("/new", "") => self.leave_chat(),
            ("/rename", name) => self.rename(name),
            ("/resume", "") => self.open_resume(),
            ("/compact", "") => match self.chat.compact(false) {
                Ok(plan) => self.compact(plan, None),
                Err(error) => self.notice = Some(format!("Nothing done: {error}.")),
            },
            ("/suggest", "") => self.toggle_suggestions(),
            ("/model", "") => self.open_picker(),
            ("/login", "") => self.sign_in(false),
            ("/login", "new") => self.sign_in(true),
            ("/logout", "") => self.sign_out(),
            ("/effort", "") => self.chat.cycle_effort(),
            ("/effort", level) => {
                if let Err(error) = self.chat.set_effort(level.trim()) {
                    self.notice = Some(error.to_string());
                }
            }
            (command, "") if command.starts_with('/') && !command[1..].contains(['/', '\n']) => {
                self.notice = Some(format!("Unknown command `{command}`. Try **/help**."));
            }
            _ => self.ask(text.to_owned()),
        }
        true
    }

    fn ask(&mut self, prompt: String) {
        if self.chat.model.is_none() {
            self.notice = Some(if self.loading.is_some() {
                "Still looking for models; send again in a moment.".to_owned()
            } else {
                "No model chosen. **/model** choose one · **/login** use ChatGPT".to_owned()
            });
            return self.composer.insert(&prompt);
        }
        self.resent = false;
        self.go_on(ChatInput::Prompt(prompt));
    }

    /// Continues the chat, after making room if it is nearly full.
    fn go_on(&mut self, input: ChatInput) {
        if self.chat.is_full(&input)
            && let Ok(plan) = self.chat.compact(false)
        {
            return self.compact(plan, Some(input));
        }
        self.send(input);
    }

    fn send(&mut self, input: ChatInput) {
        let ask = match self.chat.ask(input) {
            Ok(ask) => ask,
            Err(error) => return self.chat.receive(Err(error)),
        };
        let backends = self.backends.clone();
        let waker = self.waker.clone();
        let (sender, updates) = mpsc::channel();
        let task = self.runtime.spawn(async move {
            let send = |update| {
                let open = sender.send(update).is_ok();
                waker.wake();
                open
            };
            let mut stream = match ask.send(&backends).await {
                Ok((stream, picked)) => {
                    if let Some(effort) = picked {
                        send(Update::Picked(effort));
                    }
                    stream
                }
                Err(error) => {
                    send(Update::Event(Err(error)));
                    return;
                }
            };
            loop {
                let event = stream.next().await;
                let last = matches!(event, Ok(Event::Done { .. }) | Err(_));
                if !send(Update::Event(event)) || last {
                    return;
                }
            }
        });
        self.reply = Some(Reply {
            updates,
            task: task.abort_handle(),
        });
    }

    fn view(&mut self) -> View<Msg> {
        while let Some(step) = self.chat.next_step(&mut self.drawn) {
            match step {
                Step::Turn(index, turn) => self.finished.extend(turn_view(index, turn)),
                Step::Compaction(index, made) => self.finished.push(compaction_view(index, made)),
            }
        }
        let done = self.drawn.turns;
        let mut transcript = self.finished.clone();
        if let Some(turn) = self.chat.turns.get(done) {
            transcript.extend(turn_view(done, turn));
        } else if let Some(compacting) = &self.compacting
            && let Some(ChatInput::Prompt(next)) = &compacting.next
        {
            transcript.push(prompt_view(done, next));
        }
        if transcript.is_empty() {
            transcript.push(self.welcome());
        }
        let view = View::new()
            .main(ui::col().children(transcript))
            .dock(nodes![ui::col().key("stack").children(self.dock())]);
        if let Some(resume) = &self.resume {
            return view.layer(ui::col().child(resume.view()));
        }
        match self.picker {
            Some(row) => view.layer(ui::col().child(self.picker_view(row))),
            None => view,
        }
    }

    /// The models to choose from, over the composer's model chip.
    fn picker_view(&self, marked: usize) -> Node<Msg> {
        let models = self.catalog.models.iter().enumerate().map(|(row, model)| {
            let item = ui::item(model.name.clone())
                .key(row.to_string())
                .detail(match model.provider {
                    Provider::Server => "local server",
                    Provider::ChatGpt => "ChatGPT plan",
                })
                .on_click(Msg::Pick(row));
            match model.context_len {
                Some(len) => item.value(tokens(len)),
                None => item,
            }
        });
        let mut rows: Vec<Node<Msg>> = models.map(Into::into).collect();
        if self.account.is_none() && self.loading.is_none() {
            let row = rows.len();
            rows.push(
                ui::item("Continue with ChatGPT")
                    .key(row.to_string())
                    .detail("use your plan's models")
                    .on_click(Msg::Pick(row))
                    .into(),
            );
        }
        let mut picker = ui::overlay()
            .key("picker")
            .head("Model")
            .anchor(Anchor::Node {
                id: MODEL_CHIP.to_owned(),
                above: true,
            })
            .size(OverlaySize::Md)
            .actions(ui::Actions::new().outside("close"))
            .on_action("close", Msg::ClosePicker)
            .child(
                ui::list()
                    .key("list")
                    .selected(format!("{PICKER_LIST}.{marked}"))
                    .empty(if self.loading.is_some() {
                        "Looking for models…"
                    } else {
                        "No models"
                    })
                    .children(rows),
            );
        for (index, problem) in self.catalog.problems.iter().enumerate() {
            let text = ui::text(ui::span(problem.clone()).style("muted"));
            picker = picker.child(text.key(format!("problem{index}")));
        }
        picker.into()
    }

    fn welcome(&self) -> Node<Msg> {
        ui::card()
            .key("welcome")
            .role("omp.welcome")
            .child(ui::text(ui::span("ferrite").style("strong")).key("name"))
            .child(ui::text(ui::span("Type a message, or /help").style("muted")).key("hint"))
            .into()
    }

    /// The working line, a notice if there is one, and the composer.
    fn dock(&self) -> Vec<Node<Msg>> {
        let busy = self.is_busy();
        let mut dock = Vec::with_capacity(4);
        if self.compacting.is_some() {
            let key = format!("compacting{}", self.chat.compactions.len());
            dock.push(working_view(key, "Compacting the chat"));
        } else if busy {
            let key = format!("working{}", self.chat.turns.len());
            dock.push(working_view(key, "Working"));
        }
        if let Some(notice) = &self.notice {
            dock.push(ui::md(notice.clone()).key("notice").into());
        }
        if !dock.is_empty() {
            // Keeps clear of the labels on the composer's context line.
            dock.push(ui::spacer().key("gap").size(Gap::Lg).into());
        }

        let editor = ui::editor()
            .key("editor")
            .text(self.composer.text())
            .cursor(self.composer.cursor())
            .placeholder("Message")
            .ghost(
                self.shown_suggestion()
                    .map_or(String::new(), |guess| format!("{guess}  ⇥")),
            )
            .max_lines(12u32)
            .sendable(!busy)
            .on_edit(|edit| Msg::Edit(edit.clone()))
            .on_undo(Msg::Undo)
            .on_send(|text| Msg::Send(text.to_owned()))
            .on_focus(Msg::Focus);
        let model = match &self.chat.model {
            Some(model) => model.name.as_str(),
            None if self.loading.is_some() => "Looking for models…",
            None => "No model",
        };
        let model = ui::row()
            .key("model")
            .title("Choose a model  /model")
            .on_click(Msg::TogglePicker)
            .role("omp.composer.model")
            .align(Align::Center)
            .gap(Gap::Xs)
            .child(ui::icon("model").key("icon"))
            .child(ui::text(model).key("name"));
        let effort = self.effort_view();
        let submit: Node<Msg> = if busy {
            ui::text("Stop")
                .key("stop")
                .role("omp.composer.stop")
                .tone(Tone::Error)
                .title("Stop  esc")
                .on_click(Msg::Stop)
                .into()
        } else {
            ui::kbd(["enter"])
                .key("send")
                .role("omp.composer.send")
                .title("Send  ⏎")
                .on_click(Msg::SendDraft)
                .into()
        };
        let mut bar = ui::row()
            .key("bar")
            .role("omp.composer.bar")
            .align(Align::Center)
            .gap(Gap::Sm)
            .child(model)
            .child(effort);
        if self.uses_plan() {
            bar = bar.child(
                ui::text(ui::span("Using ChatGPT plan").style("muted"))
                    .key("plan")
                    .title("Manage usage in ChatGPT")
                    .href(USAGE_URL),
            );
        }
        let bar = bar.child(self.facts()).child(submit);
        let composer = ui::col().key("composer").role("omp.editor");
        dock.push(
            match self.context_view() {
                Some(context) => composer.child(context),
                None => composer,
            }
            .child(
                ui::row()
                    .key("line")
                    .role("omp.composer.line")
                    .child(editor.grow(1.0)),
            )
            .child(bar)
            .into(),
        );
        dock
    }

    fn uses_plan(&self) -> bool {
        let model = self.chat.model.as_ref();
        model.is_some_and(|model| model.provider == Provider::ChatGpt)
    }

    /// The effort level, with what auto picked last.
    fn effort_view(&self) -> Node<Msg> {
        let effort = self.chat.effort();
        let last = self.chat.turns.last().and_then(|turn| turn.picked);
        let (label, dial) = match last {
            Some(picked) if effort == Effort::Auto => {
                (format!("auto · {}", picked.name()), picked.name())
            }
            _ => (effort.name().to_owned(), effort.name()),
        };
        ui::row()
            .key("effort")
            .role("omp.composer.effort")
            .align(Align::Center)
            .gap(Gap::Xs)
            .title("How hard to think  ⇧⇥")
            .on_click(Msg::CycleEffort)
            .child(ui::effort(dial).key("glyph"))
            .child(ui::text(label).key("level"))
            .into()
    }

    /// The context used, as a line along the composer's top edge.
    fn context_view(&self) -> Option<Node<Msg>> {
        let len = self.chat.model.as_ref()?.context_len?;
        let used = self.chat.used;
        let share = (f64::from(used) / f64::from(len)).min(1.0);
        let mut title = format!("{used} of {len} tokens used");
        let mut total = vec![ui::span(tokens(len))];
        match self.chat.compactions.len() {
            0 => {}
            times => {
                total.push(ui::span(format!(" ×{times}")).style("dim"));
                title += &format!("\nCompacted {times}×");
            }
        }
        let marks = self.chat.compact_at().map(|at| MeterMark {
            at: f64::from(at) / f64::from(len),
            icon: Some(Icon::Wand),
            title: Some(format!("Compacts at {} tokens", tokens(at))),
            ..MeterMark::default()
        });
        let marks = marks.into_iter().collect::<Vec<_>>();
        let meter = ui::meter()
            .key("context")
            .role("omp.composer.context")
            .style(MeterStyle::Bar)
            .value(share)
            .marks(marks)
            .thresholds(Thresholds {
                warn: Some(0.5),
                bad: Some(0.9),
            })
            .label(format!("{:.0}%", share * 100.0))
            .total(total)
            .title(title);
        Some(meter.into())
    }

    /// Speed of the last reply. Always there, as it also fills the bar.
    fn facts(&self) -> Node<Msg> {
        let facts = ui::status()
            .key("facts")
            .role("omp.composer.extras")
            .transparent(true)
            .grow(1.0);
        match self.chat.turns.last().and_then(|turn| turn.speed) {
            Some(speed) => facts.child(
                ui::seg(format!("{speed:.0} tok/s"))
                    .key("speed")
                    .side(Side::Right),
            ),
            None => facts,
        }
        .into()
    }
}

/// The prompt, the reasoning and the answer. The reasoning is a reply of its
/// own because Tern folds replies that hold only thoughts, and lines them up
/// with tool calls.
fn turn_view(index: usize, turn: &Turn) -> Vec<Node<Msg>> {
    let mut nodes = Vec::with_capacity(3);
    if let Some(prompt) = turn.prompt() {
        nodes.push(prompt_view(index, prompt));
    }
    if turn.phase == Phase::Thinking || turn.thought_for.is_some() {
        nodes.push(
            ui::col()
                .key(format!("thoughts{index}"))
                .role("omp.assistant")
                .child(thought_view(turn))
                .into(),
        );
    }

    let ending = match &turn.phase {
        Phase::Stopped => Some(("Stopped".to_owned(), "muted")),
        Phase::CutOff => Some(("Cut off at the length limit".to_owned(), "warning")),
        Phase::Failed(error) => Some((error.clone(), "error")),
        _ => None,
    };
    let stopped = turn.phase == Phase::Stopped;
    let reply = |key: String| {
        ui::col()
            .key(key)
            .role("omp.assistant")
            .gap(Gap::Md)
            .prop("interrupted", stopped)
    };
    let mut ending =
        ending.map(|(text, style)| ui::text(ui::span(text).style(style)).key("ending"));
    let answer = (!turn.answer.is_empty()).then(|| {
        ui::md(turn.answer.clone())
            .key("answer")
            .stream(turn.phase == Phase::Answering)
    });
    // The ending goes last, which is after the calls if there are any.
    let first = ending.take_if(|_| turn.calls.is_empty());
    if answer.is_some() || first.is_some() {
        let mut node = reply(format!("reply{index}"));
        if let Some(answer) = answer {
            node = node.child(answer);
        }
        if let Some(ending) = first {
            node = node.child(ending);
        }
        nodes.push(node.into());
    }
    for (call, view) in turn.calls.iter().enumerate() {
        nodes.push(call_view(format!("call{index}-{call}"), view, stopped));
    }
    if let Some(ending) = ending {
        nodes.push(reply(format!("ended{index}")).child(ending).into());
    }
    nodes
}

/// A tool call, unfolding to its output.
fn call_view(key: String, call: &Call, stopped: bool) -> Node<Msg> {
    let (title, argument, kind, access) = match call.name.as_str() {
        "read" => ("Read", "path", TargetKind::Path, "read"),
        "bash" => ("Run", "command", TargetKind::Command, "execute"),
        name => (name, "", TargetKind::Text, "read"),
    };
    // Shown as written if it is not what it should be.
    let target = serde_json::from_str::<serde_json::Value>(&call.arguments)
        .ok()
        .and_then(|arguments| Some(arguments[argument].as_str()?.to_owned()))
        .unwrap_or_else(|| call.arguments.clone());
    let tool = ui::tool(&call.name)
        .key(key)
        .title(title)
        .target(target)
        .target_kind(kind)
        .prop("access", access)
        .collapsible(true)
        .collapsed(true)
        .preview(ToolPreview::Tail(8));
    let output = |text: &str| ui::ansi(text).key("output");
    match &call.output {
        None if call.live.is_empty() => tool.status(Status::Running).age(0),
        None => tool
            .status(Status::Running)
            .age(0)
            .child(output(&call.live)),
        Some(done) => tool
            .status(match done.failed {
                true if stopped => Status::Cancelled,
                true => Status::Error,
                false => Status::Done,
            })
            .meta(vec![done.summary.as_str().into()])
            .took(done.took.as_millis() as u64)
            .child(output(&done.text)),
    }
    .into()
}

fn prompt_view(index: usize, prompt: &str) -> Node<Msg> {
    ui::card()
        .key(format!("prompt{index}"))
        .role("omp.user")
        .tone(Tone::User)
        .child(ui::md(prompt.to_owned()).key("text"))
        .into()
}

/// The line where the chat was compacted; it unfolds to the note.
fn compaction_view(index: usize, compaction: &Compaction) -> Node<Msg> {
    let sizes = format!(
        "Compacted · {} → {} tokens",
        tokens(compaction.before),
        tokens(compaction.after)
    );
    ui::section()
        .key(format!("compaction{index}"))
        .role("omp.compaction")
        .collapsible(true)
        .collapsed(true)
        .head(ui::text(ui::span(sizes).style("muted")))
        .child(ui::md(compaction.note().to_owned()).key("note"))
        .into()
}

/// The reasoning. `collapsed` never changes, so updates leave alone what the
/// user opened or closed.
fn thought_view(turn: &Turn) -> Node<Msg> {
    let section = ui::section()
        .key("thought")
        .collapsible(true)
        .collapsed(true)
        .child(
            ui::md(turn.thoughts.clone())
                .key("text")
                .stream(turn.thought_for.is_none()),
        );
    match turn.thought_for {
        Some(time) => {
            let head = format!("Thought for {:.1}s", time.as_secs_f32());
            section
                .role("omp.thinking")
                .prop("took", time.as_millis() as u64)
                .head(ui::text(ui::span(head).style("muted")))
        }
        None => section
            .role("omp.thinking.live")
            .head(ui::row().gap(Gap::Sm).children(nodes![
                ui::spinner()
                    .key("spinner")
                    .style(SpinnerStyle::Starburst)
                    .role("omp.thinking.spin"),
                ui::text(ui::span("Thinking…").style("muted")).key("label"),
                // Tern counts from when this first arrives.
                ui::elapsed().key("time").age(0),
            ])),
    }
    .into()
}

/// The line over the composer while something is on its way. A new key starts
/// the timer over.
fn working_view(key: String, label: &str) -> Node<Msg> {
    ui::row()
        .key(key)
        .role("omp.working")
        .align(Align::Center)
        .gap(Gap::Sm)
        .children(nodes![
            ui::spinner()
                .key("spinner")
                .style(SpinnerStyle::Starburst)
                .tone(Tone::Accent),
            ui::elapsed().key("time").age(0),
            ui::text("·").key("sep").role("omp.working.sep"),
            ui::shimmer(label).key("label").role("omp.working.label"),
        ])
        .into()
}

/// Failing is fine: the address is on screen too.
fn open_browser(url: &str) {
    let opener = if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let _ = Command::new(opener)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

fn tokens(count: u32) -> String {
    match count {
        0..1000 => count.to_string(),
        1000..10_000 => format!("{:.1}k", count as f32 / 1000.0),
        _ => format!("{}k", count / 1000),
    }
}
