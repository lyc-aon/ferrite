//! The chat window in Tern: this describes the transcript and composer as a
//! tree, and Tern does layout, Markdown, folding and motion.
//!
//! The `omp.*` roles name parts Tern's chat styles know, so the window looks
//! like omp's and follows the user's chat settings (style, width, folding).

use crate::app::{App, tokens};
use crate::backend::{Call, Provider};
use crate::chat::{Compaction, Input as ChatInput, Phase, Seen, Step, Turn};
use crate::responses::USAGE_URL;
use crate::resume::{Do, Resume, short_age, short_path, short_size};
use crate::tools;
use anyhow::Result;
use std::time::SystemTime;
use tern_sdk::ui::{
    self, Align, Anchor, ColumnFormat, Confirm, Gap, Icon, MeterMark, MeterStyle, OverlaySize,
    PickerAction, PickerColumn, PickerItem, PickerPreview, PickerSize, Side, SpinnerStyle, Status,
    TargetKind, Thresholds, Tone, ToolPreview, View,
};
use tern_sdk::wire::{Edit, feature};
use tern_sdk::{Font, Input, Node, Options, Session, Surface, SurfaceOptions, Waker, nodes};

const EDITOR: &str = "dock.stack.composer.line.editor";
const PICKER_LIST: &str = "layer.picker.list";
const MODEL_CHIP: &str = "dock.stack.composer.bar.model";

/// The chat's surface in Tern.
pub struct Window {
    session: Session<Msg>,
    surface: Surface,
}

impl Window {
    /// Opens the window. `None` if this is not Tern.
    pub fn open() -> Result<Option<Self>> {
        let options = Options::new()
            .app("ferrite")
            .version(env!("CARGO_PKG_VERSION"))
            .feature(feature::EDIT)
            .feature(feature::UNDO)
            .feature(feature::SEND);
        let Some(mut session) = Session::<Msg>::connect(options)? else {
            return Ok(None);
        };
        let surface = session.open(
            SurfaceOptions::inline()
                .title("ferrite")
                .chat(true)
                .font(Font::Sans),
        )?;
        Ok(Some(Self { session, surface }))
    }

    pub fn waker(&self) -> Waker {
        self.session.waker().expect("a real terminal has a waker")
    }

    /// Runs the chat until the user quits.
    pub fn run(self, mut app: App<'_>) -> Result<()> {
        let Self {
            mut session,
            surface,
        } = self;
        let mut drawn = Drawn::default();
        session.render(surface, app.view(&mut drawn))?;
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
                    Msg::TogglePicker => app.toggle_picker(),
                    Msg::ClosePicker => app.picker = None,
                    Msg::Pick(row) => app.pick(row),
                    Msg::Resume(action) => app.resume_act(action),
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
            session.render(surface, app.view(&mut drawn))?;
            if let Some(name) = app.new_title() {
                session.write_raw(format!("\x1b]0;{name}\x07").as_bytes())?;
            }
        }
        app.stop();
        app.save();
        // Gives the tab back to the shell.
        session.write_raw(b"\x1b]0;\x07")?;
        session.close()?;
        Ok(())
    }
}

/// Finished turns as rendered. Clones share their content, so Tern's diff
/// skips them however long the conversation gets.
#[derive(Default)]
struct Drawn {
    /// The chat they are from, as `App::chats` counts.
    chat: u32,
    nodes: Vec<Node<Msg>>,
    /// What `nodes` holds.
    seen: Seen,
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
    Resume(Do),
    /// The composer's buttons.
    SendDraft,
    Stop,
}

impl App<'_> {
    fn view(&self, drawn: &mut Drawn) -> View<Msg> {
        if drawn.chat != self.chats {
            *drawn = Drawn {
                chat: self.chats,
                ..Drawn::default()
            };
        }
        while let Some(step) = self.chat.next_step(&mut drawn.seen) {
            match step {
                Step::Turn(index, turn) => drawn.nodes.extend(turn_view(index, turn)),
                Step::Compaction(index, made) => drawn.nodes.push(compaction_view(index, made)),
            }
        }
        let done = drawn.seen.turns;
        let mut transcript = drawn.nodes.clone();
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
            .title("Choose a model  ^L")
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

    /// The effort level, with what auto picked last.
    fn effort_view(&self) -> Node<Msg> {
        let (label, level) = self.shown_effort();
        ui::row()
            .key("effort")
            .role("omp.composer.effort")
            .align(Align::Center)
            .gap(Gap::Xs)
            .title("How hard to think  ⇧⇥")
            .on_click(Msg::CycleEffort)
            .child(ui::effort(level.name()).key("glyph"))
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

impl Resume {
    fn view(&self) -> Node<Msg> {
        let shown = self.shown();
        let now = SystemTime::now();
        let items = shown.iter().enumerate().map(|(row, chat)| {
            let mut item = PickerItem::new(row.to_string(), chat.title.as_str());
            let age = now.duration_since(chat.changed).unwrap_or_default();
            item.facts.insert("age".into(), short_age(age).into());
            item.facts
                .insert("size".into(), short_size(chat.size).into());
            if self.everywhere {
                item.facts
                    .insert("folder".into(), short_path(&chat.folder).into());
            }
            item
        });
        let current = shown
            .iter()
            .position(|chat| self.current.as_ref() == Some(&chat.path));
        let column = |id: &str, format, priority| PickerColumn {
            id: id.into(),
            format: Some(format),
            priority: Some(priority),
            ..PickerColumn::default()
        };
        let mut columns = vec![
            column("age", ColumnFormat::Time, 3.0),
            column("size", ColumnFormat::Dim, 1.0),
        ];
        if self.everywhere {
            columns.insert(0, column("folder", ColumnFormat::Text, 2.0));
        }
        let action = |id: &str, label: &str, key: &str| PickerAction {
            id: id.into(),
            label: Some(label.into()),
            keys: vec![key.into()],
            ..PickerAction::default()
        };
        let here = short_path(&self.folder);
        let mut picker = ui::picker()
            .key("resume")
            .size(PickerSize::Lg)
            .preview(PickerPreview::None)
            .icon(Icon::History)
            .noun("chats")
            .query(self.query.text())
            .cursor(self.query.cursor())
            .placeholder(if self.everywhere {
                "Search all chats…".to_owned()
            } else {
                format!("Search chats in {here}…")
            })
            .columns(columns)
            .items(items.collect::<Vec<_>>())
            .selected(self.marked.to_string())
            .current(current.iter().map(usize::to_string).collect::<Vec<_>>())
            .actions(vec![
                action("delete", "Delete", "ctrl+d"),
                action(
                    "everywhere",
                    if self.everywhere {
                        "This folder"
                    } else {
                        "All folders"
                    },
                    "tab",
                ),
                PickerAction {
                    end: Some(true),
                    ..action("close", "Close", "esc")
                },
                PickerAction {
                    primary: Some(true),
                    ..action("open", "Resume", "enter")
                },
            ])
            .on_select(|row| Msg::Resume(Do::Mark(row.parse().unwrap_or(0))))
            .on_activate(|row| Msg::Resume(Do::Open(row.parse().unwrap_or(0))))
            .on_action("delete", Msg::Resume(Do::AskDelete))
            .on_action("everywhere", Msg::Resume(Do::Everywhere))
            .on_action("close", Msg::Resume(Do::Close))
            .on_action("open", Msg::Resume(Do::Confirm))
            .on_action("clear", Msg::Resume(Do::ClearSearch))
            .on_action("confirm", Msg::Resume(Do::Confirm))
            .on_action("cancel", Msg::Resume(Do::Close));
        if self.deleting {
            picker = picker.confirm(Confirm {
                text: "Delete this chat for good?".into(),
                act: None,
                label: None,
            });
        }
        picker.into()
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
    let (title, target) = tools::describe(call);
    let (kind, access) = match call.name.as_str() {
        "read" => (TargetKind::Path, "read"),
        "bash" => (TargetKind::Command, "execute"),
        _ => (TargetKind::Text, "read"),
    };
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
