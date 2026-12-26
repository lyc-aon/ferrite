//! The conversation as rows, and which of them show.

use super::markdown;
use super::text::{Break, Piece, Row, fit, width, wrap};
use crate::app::{App, tokens};
use crate::backend::Call;
use crate::chat::{Compaction, Input, Phase, Seen, Step, Turn};
use crate::tools;
use ansi_to_tui::IntoText;
use ratatui::style::{Color, Modifier, Style};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

const DIM: Style = Style::new().add_modifier(Modifier::DIM);
const BOLD: Style = Style::new().add_modifier(Modifier::BOLD);
const THOUGHT: Style = DIM.add_modifier(Modifier::ITALIC);
/// How many lines of a running command's output show while it is folded.
const PREVIEW: usize = 8;
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// A part that unfolds, by the index of its turn or compaction. Those of a call
/// are its turn's and its own.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Fold {
    Thoughts(usize),
    Call(usize, usize),
    Note(usize),
}

#[derive(Default)]
struct Folds {
    /// Whether parts are open unless in `others`.
    open: bool,
    others: HashSet<Fold>,
}

impl Folds {
    fn is_open(&self, fold: Fold) -> bool {
        self.others.contains(&fold) != self.open
    }

    fn mark(&self, fold: Fold) -> &'static str {
        if self.is_open(fold) { "▾" } else { "▸" }
    }
}

/// When the live parts were first seen.
type Clock = HashMap<Fold, Instant>;

enum Part {
    Turn(usize),
    Compaction(usize),
}

#[derive(Default)]
pub struct Transcript {
    /// The chat this is, as `App::chats` counts.
    chat: u32,
    width: usize,
    /// What is over, laid out once.
    done: Vec<(Part, Vec<Row>)>,
    /// What `done` holds.
    seen: Seen,
    live: Vec<Row>,
    folds: Folds,
    clock: Clock,
    turns: usize,
    /// The first row that shows, unless the end does.
    top: Option<usize>,
    height: usize,
}

impl Transcript {
    /// Brings the rows up to date with the chat.
    pub fn update(&mut self, app: &App<'_>, width: usize) {
        if self.chat != app.chats {
            *self = Self {
                chat: app.chats,
                width,
                height: self.height,
                ..Self::default()
            };
        }
        if self.width != width {
            let before = self.len();
            self.width = width;
            for (part, rows) in &mut self.done {
                *rows = lay_out(part, app, width, &self.folds, &mut self.clock);
            }
            // About the same place.
            self.top = self.top.map(|top| top * self.len() / before.max(1));
        }
        while let Some(step) = app.chat.next_step(&mut self.seen) {
            let part = match step {
                Step::Turn(index, _) => Part::Turn(index),
                Step::Compaction(index, _) => Part::Compaction(index),
            };
            self.clock.clear();
            let rows = lay_out(&part, app, width, &self.folds, &mut self.clock);
            self.done.push((part, rows));
        }
        let turns = &app.chat.turns;
        if turns.len() > self.turns && turns.last().is_some_and(|turn| turn.prompt().is_some()) {
            // The user wants to see the reply.
            self.top = None;
        }
        self.turns = turns.len();
        self.live = if let Some(turn) = turns.get(self.seen.turns) {
            turn_rows(self.seen.turns, turn, width, &self.folds, &mut self.clock)
        } else if let Some(compacting) = &app.compacting
            && let Some(Input::Prompt(next)) = &compacting.next
        {
            prompt_rows(next, width)
        } else if self.done.is_empty() {
            welcome()
        } else {
            Vec::new()
        };
    }

    fn len(&self) -> usize {
        self.done.iter().map(|(_, rows)| rows.len()).sum::<usize>() + self.live.len()
    }

    /// The rows for a view `height` high, and how many there are below it.
    pub fn show(&mut self, height: usize) -> (impl Iterator<Item = &Row>, usize) {
        self.height = height;
        let end = self.len().saturating_sub(height);
        self.top = self.top.filter(|&top| top < end);
        let top = self.top.unwrap_or(end);
        let rows = self.done.iter().flat_map(|(_, rows)| rows);
        let rows = rows.chain(&self.live).skip(top).take(height);
        (rows, end - top)
    }

    pub fn scroll(&mut self, by: isize) {
        let end = self.len().saturating_sub(self.height);
        let top = self.top.unwrap_or(end).saturating_add_signed(by);
        self.top = (top < end).then_some(top);
    }

    pub fn page(&mut self, pages: isize) {
        self.scroll(pages * self.height.saturating_sub(2).max(1) as isize);
    }

    /// Unfolds a part, or folds it again.
    pub fn toggle(&mut self, fold: Fold, app: &App<'_>) {
        if !self.folds.others.remove(&fold) {
            self.folds.others.insert(fold);
        }
        // What was clicked stays in place.
        let end = self.len().saturating_sub(self.height);
        self.top = Some(self.top.unwrap_or(end));
        for (part, rows) in &mut self.done {
            let holds = match (&part, fold) {
                (Part::Turn(index), Fold::Thoughts(turn) | Fold::Call(turn, _)) => *index == turn,
                (Part::Compaction(index), Fold::Note(note)) => *index == note,
                _ => false,
            };
            if holds {
                *rows = lay_out(part, app, self.width, &self.folds, &mut self.clock);
            }
        }
    }

    /// Unfolds everything, or folds it again.
    pub fn toggle_all(&mut self, app: &App<'_>) {
        self.folds = Folds {
            open: !self.folds.open,
            others: HashSet::new(),
        };
        for (part, rows) in &mut self.done {
            *rows = lay_out(part, app, self.width, &self.folds, &mut self.clock);
        }
    }
}

fn lay_out(part: &Part, app: &App<'_>, width: usize, folds: &Folds, clock: &mut Clock) -> Vec<Row> {
    match *part {
        Part::Turn(index) => turn_rows(index, &app.chat.turns[index], width, folds, clock),
        Part::Compaction(index) => note_rows(index, &app.chat.compactions[index], width, folds),
    }
}

fn welcome() -> Vec<Row> {
    vec![
        Row::default(),
        Row::new(&[Piece::new("ferrite", BOLD)]),
        Row::new(&[Piece::new("Type a message, or /help", DIM)]),
    ]
}

/// As typed: what the user pasted is not always Markdown.
fn prompt_rows(prompt: &str, width: usize) -> Vec<Row> {
    let bar = [Piece::new("┃ ", Style::new().fg(Color::Cyan))];
    let text = [Piece::new(prompt.trim_end(), Style::new())];
    let rows = wrap(&text, width - 2, Break::Words).into_iter();
    let rows = rows.map(|row| row.behind(&bar));
    std::iter::once(Row::default()).chain(rows).collect()
}

/// Thoughts and calls stand close together, across turns too; prompts and
/// answers stand apart.
fn turn_rows(
    index: usize,
    turn: &Turn,
    width: usize,
    folds: &Folds,
    clock: &mut Clock,
) -> Vec<Row> {
    let mut rows = Vec::new();
    if let Some(prompt) = turn.prompt() {
        rows = prompt_rows(prompt, width);
    }
    let mut apart = !rows.is_empty();
    if turn.phase == Phase::Thinking || turn.thought_for.is_some() {
        if std::mem::take(&mut apart) {
            rows.push(Row::default());
        }
        rows.extend(thought_rows(index, turn, width, folds, clock));
    }
    if !turn.answer.is_empty() {
        rows.push(Row::default());
        rows.extend(markdown::render(&turn.answer, width, Style::new()));
        apart = true;
    }
    if !turn.calls.is_empty() && apart {
        rows.push(Row::default());
    }
    let stopped = turn.phase == Phase::Stopped;
    for (at, call) in turn.calls.iter().enumerate() {
        let fold = Fold::Call(index, at);
        rows.extend(call_rows(fold, call, stopped, width, folds, clock));
    }
    let (text, style) = match &turn.phase {
        Phase::Stopped => ("Stopped", DIM),
        Phase::CutOff => (
            "Cut off at the length limit",
            Style::new().fg(Color::Yellow),
        ),
        Phase::Failed(error) => (error.as_str(), Style::new().fg(Color::Red)),
        _ => return rows,
    };
    rows.push(Row::default());
    rows.extend(wrap(&[Piece::new(text, style)], width, Break::Words));
    rows
}

fn thought_rows(
    index: usize,
    turn: &Turn,
    width: usize,
    folds: &Folds,
    clock: &mut Clock,
) -> Vec<Row> {
    let fold = Fold::Thoughts(index);
    let head = match turn.thought_for {
        Some(time) => format!("{} Thought for {}", folds.mark(fold), took(time)),
        None => {
            let time = running(clock, fold);
            format!("{} Thinking… {}", spinner(time), elapsed(time))
        }
    };
    let mut rows = vec![Row::new(&[Piece::new(head, DIM)])];
    rows[0].fold = Some(fold);
    if folds.is_open(fold) {
        let text = markdown::render(&turn.thoughts, width - 2, THOUGHT);
        rows.extend(indented(text));
    }
    rows
}

fn call_rows(
    fold: Fold,
    call: &Call,
    stopped: bool,
    room: usize,
    folds: &Folds,
    clock: &mut Clock,
) -> Vec<Row> {
    let (title, target) = tools::describe(call);
    let (mark, facts, style) = match &call.output {
        None => {
            let time = running(clock, fold);
            (spinner(time), elapsed(time), DIM)
        }
        Some(done) => {
            let mut facts = done.summary.clone();
            if done.took >= Duration::from_millis(100) {
                if !facts.is_empty() {
                    facts += " · ";
                }
                facts += &took(done.took);
            }
            if done.failed && facts.is_empty() {
                facts.push_str("failed");
            }
            let style = if done.failed && !stopped {
                Style::new().fg(Color::Red)
            } else {
                DIM
            };
            (folds.mark(fold), facts, style)
        }
    };
    let taken = width(mark) + width(title) + width(&facts) + 4;
    let mut line = target.lines().next().unwrap_or_default().to_owned();
    if line.len() < target.trim_end().len() {
        line.push_str(" …");
    }
    let shown = fit(&line, room.saturating_sub(taken));
    let mut rows = vec![Row::new(&[
        Piece::new(format!("{mark} "), DIM),
        Piece::new(title, BOLD),
        Piece::new(format!(" {shown}  "), Style::new()),
        Piece::new(facts, style),
    ])];
    rows[0].fold = Some(fold);

    let open = folds.is_open(fold);
    let inner = room - 4;
    if open && shown != target {
        let target = [Piece::new(target.trim_end(), Style::new())];
        rows.extend(barred(wrap(&target, inner, Break::Anywhere)));
        rows.extend(barred(vec![Row::default()]));
    }
    let output = match &call.output {
        Some(done) if open => done.text.trim_end(),
        Some(_) => return rows,
        None => call.live.trim_end(),
    };
    if !output.is_empty() {
        let mut output = wrap(&colored(output), inner, Break::Anywhere);
        if !open {
            output.drain(..output.len().saturating_sub(PREVIEW));
        }
        rows.extend(barred(output));
    }
    rows
}

/// The line where the chat was compacted; it unfolds to the note.
fn note_rows(index: usize, compaction: &Compaction, width: usize, folds: &Folds) -> Vec<Row> {
    let fold = Fold::Note(index);
    let head = format!(
        "{} Compacted · {} → {} tokens",
        folds.mark(fold),
        tokens(compaction.before),
        tokens(compaction.after)
    );
    let mut rows = vec![Row::default(), Row::new(&[Piece::new(head, DIM)])];
    rows[1].fold = Some(fold);
    if folds.is_open(fold) {
        let note = markdown::render(compaction.note(), width - 4, Style::new());
        rows.extend(barred(note));
    }
    rows
}

fn indented(rows: Vec<Row>) -> impl Iterator<Item = Row> {
    let indent = [Piece::new("  ", Style::new())];
    rows.into_iter().map(move |row| row.behind(&indent))
}

fn barred(rows: Vec<Row>) -> impl Iterator<Item = Row> {
    let bar = [Piece::new("  │ ", DIM)];
    rows.into_iter().map(move |row| row.behind(&bar))
}

/// Output with the colors its escape sequences ask for.
fn colored(output: &str) -> Vec<Piece> {
    let Ok(text) = output.into_text() else {
        return vec![Piece::new(output, Style::new())];
    };
    let mut pieces = Vec::new();
    for (index, line) in text.lines.into_iter().enumerate() {
        if index > 0 {
            pieces.push(Piece::new("\n", Style::new()));
        }
        let spans = line.spans.into_iter();
        pieces.extend(spans.map(|span| Piece::new(span.content, span.style)));
    }
    pieces
}

fn running(clock: &mut Clock, fold: Fold) -> Duration {
    clock.entry(fold).or_insert_with(Instant::now).elapsed()
}

pub fn spinner(time: Duration) -> &'static str {
    SPINNER[time.as_millis() as usize / 100 % SPINNER.len()]
}

/// How long something has been going on.
pub fn elapsed(time: Duration) -> String {
    match time.as_secs() {
        seconds @ 0..60 => format!("{seconds}s"),
        seconds => format!("{}m {:02}s", seconds / 60, seconds % 60),
    }
}

/// How long something took.
fn took(time: Duration) -> String {
    if time < Duration::from_secs(60) {
        format!("{:.1}s", time.as_secs_f32())
    } else {
        elapsed(time)
    }
}
