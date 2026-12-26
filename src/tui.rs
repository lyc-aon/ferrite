//! The chat window in any terminal, drawn as text. It fills the window (the
//! alternate screen) and gives it back as it was.
//!
//! Colors are those of the terminal's own palette, so that they suit its theme.

mod field;
mod highlight;
mod input;
mod markdown;
mod text;
mod transcript;

use crate::app::{App, open_browser, tokens};
use crate::backend::Provider;
use crate::naming;
use crate::responses::USAGE_URL;
use crate::resume::{Do, Resume, short_age, short_path, short_size};
use anyhow::Result;
use input::{Event, Reader};
use ratatui::backend::CrosstermBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::{Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Line;
use ratatui::widgets::{Block, BorderType, Clear, Widget};
use ratatui::{Frame, Terminal};
use std::io::{BufWriter, Stdout, Write, stdout};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};
use tern_sdk::term::{Terminal as _, Tty};
use tern_sdk::{Key, Waker};
use text::{Break, Piece, Row, fit, width, wrap};
use tokio::signal::unix::{SignalKind, signal};
use transcript::{Fold, Transcript, elapsed, spinner};

/// The alternate screen, then keys with all their modifiers, marked pastes and
/// mouse clicks. The keyboard mode belongs to the screen it was set on.
const ENTER: &[u8] = b"\x1b[?1049h\x1b[>1u\x1b[?2004h\x1b[?1000h\x1b[?1006h";
const LEAVE: &[u8] = b"\x1b[?1006l\x1b[?1000l\x1b[?2004l\x1b[<u\x1b[?25h\x1b[?1049l";
/// Around a frame, so that it shows all at once.
const FRAME: (&[u8], &[u8]) = (b"\x1b[?2026h", b"\x1b[?2026l");

const TICK: Duration = Duration::from_millis(100);
const HELP: &str = "\n\n**PgUp** **PgDn** or the wheel scroll · **^O** unfold everything, a click \
    unfolds one part · **^Z** undo · **⇧ drag** select text";

const MAX_WIDTH: u16 = 110;
const MIN_WIDTH: u16 = 24;
const MIN_HEIGHT: u16 = 8;
const MAX_LINES: usize = 12;
const WHEEL: isize = 3;

const DIM: Style = Style::new().add_modifier(Modifier::DIM);
const BOLD: Style = Style::new().add_modifier(Modifier::BOLD);
const MARKED: Style = Style::new().add_modifier(Modifier::REVERSED);
const PLAIN: Style = Style::new();

pub struct Screen {
    terminal: Terminal<CrosstermBackend<BufWriter<Stdout>>>,
    reader: Reader,
    ui: Ui,
    /// Last, as the rest goes out before the terminal is itself again.
    tty: Raw,
}

/// The terminal while the chat has it.
struct Raw(Tty);

impl Raw {
    fn enter() -> Result<Self> {
        let mut raw = Self(Tty::open()?);
        raw.0.write(ENTER)?;
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            // A panic elsewhere only ends its task.
            if std::thread::current().name() == Some("main") {
                let _ = stdout().write_all(LEAVE);
            }
            before(info);
        }));
        Ok(raw)
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        // The terminal may be gone.
        let _ = self.0.write(LEAVE);
    }
}

impl Screen {
    pub fn open() -> Result<Self> {
        let tty = Raw::enter()?;
        let out = BufWriter::with_capacity(1 << 16, stdout());
        Ok(Self {
            terminal: Terminal::new(CrosstermBackend::new(out))?,
            reader: Reader::new(),
            ui: Ui::default(),
            tty,
        })
    }

    pub fn waker(&self) -> Waker {
        self.tty.0.waker().expect("a real terminal has a waker")
    }

    /// Runs the chat until the user quits.
    pub fn run(mut self, mut app: App<'_>) -> Result<()> {
        app.more_help = HELP;
        let ended = self.watch(&app)?;
        let result = self.chat(&mut app, &ended);
        // Also when the terminal went away.
        app.stop();
        app.save();
        result
    }

    fn chat(&mut self, app: &mut App<'_>, ended: &AtomicBool) -> Result<()> {
        loop {
            if let Some(name) = app.new_title() {
                let title = format!("\x1b]0;{}\x07", naming::without_icon(&name));
                self.tty.0.write(title.as_bytes())?;
            }
            self.draw(app)?;
            let events = self.read(app.is_busy().then_some(TICK))?;
            app.receive();
            app.finish_jobs();
            let Some(events) = events else { break };
            for event in events {
                if !self.ui.handle(event, app) {
                    ended.store(true, Ordering::Relaxed);
                }
            }
            if ended.load(Ordering::Relaxed) {
                break;
            }
            app.save();
        }
        // Gives the tab back to the shell.
        self.tty.0.write(b"\x1b]0;\x07")?;
        Ok(())
    }

    /// Redraws when the window changes its size, and ends the chat in good
    /// order when it closes or someone asks for it.
    fn watch(&self, app: &App<'_>) -> Result<Arc<AtomicBool>> {
        let ended = Arc::new(AtomicBool::new(false));
        let _runtime = app.runtime.enter();
        for (kind, ends) in [
            (SignalKind::window_change(), false),
            (SignalKind::terminate(), true),
            (SignalKind::hangup(), true),
            (SignalKind::interrupt(), true),
        ] {
            // Tokio goes on to the handler there was, and that of `Tty` ends
            // the process at once.
            // SAFETY: the default action runs no code.
            unsafe { libc::signal(kind.as_raw_value(), libc::SIG_DFL) };
            let mut signals = signal(kind)?;
            let (waker, ended) = (self.waker(), ended.clone());
            app.runtime.spawn(async move {
                while signals.recv().await.is_some() {
                    ended.fetch_or(ends, Ordering::Relaxed);
                    waker.wake();
                }
            });
        }
        Ok(ended)
    }

    /// Waits for input, a waker or the timeout. `None` if the terminal is gone.
    fn read(&mut self, timeout: Option<Duration>) -> Result<Option<Vec<Event>>> {
        let patience = self.reader.patience();
        // `None` sorts first, but means forever.
        let timeout = [timeout, patience].into_iter().flatten().min();
        let mut bytes = [0; 8192];
        Ok(match self.tty.0.read(&mut bytes, timeout)? {
            Some(0) => None,
            Some(len) => Some(self.reader.feed(&bytes[..len])),
            None => Some(self.reader.flush()),
        })
    }

    fn draw(&mut self, app: &App<'_>) -> Result<()> {
        self.terminal.backend_mut().write_all(FRAME.0)?;
        let colors = std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty());
        self.terminal.draw(|frame| {
            self.ui.draw(frame, app);
            if !colors {
                // Crossterm would leave them out by itself, but what it writes
                // in their place also ends bold and dim text.
                for cell in &mut frame.buffer_mut().content {
                    (cell.fg, cell.bg) = (Color::Reset, Color::Reset);
                }
            }
        })?;
        self.terminal.backend_mut().write_all(FRAME.1)?;
        Ok(Write::flush(self.terminal.backend_mut())?)
    }
}

/// What a click does.
#[derive(Clone)]
enum Click {
    /// Nothing, but it does not reach what is below either.
    Nothing,
    TogglePicker,
    ClosePicker,
    Pick(usize),
    CycleEffort,
    Submit,
    Resume(Do),
    Fold(Fold),
    Open(Rc<str>),
    /// In the text of the composer.
    Text,
}

#[derive(Default)]
struct Ui {
    transcript: Transcript,
    /// Where clicks do something, topmost last.
    clicks: Vec<(Rect, Click)>,
    field_area: Rect,
    /// The first row that shows, if not all do.
    field_top: usize,
    /// What is being worked on, by count, and since when.
    working: Option<((bool, usize), Instant)>,
}

impl Ui {
    /// Returns `false` to quit.
    fn handle(&mut self, event: Event, app: &mut App<'_>) -> bool {
        match event {
            Event::Key(key) => return self.key(&key, app),
            Event::Press(x, y) => {
                let at = Position { x, y };
                let mut clicks = self.clicks.iter().rev();
                if let Some((_, click)) = clicks.find(|(area, _)| area.contains(at)) {
                    return self.click(click.clone(), at, app);
                }
            }
            Event::Wheel(steps) => {
                if app.resume.is_some() || app.picker.is_some() {
                    let key = Key::named(if steps < 0 { "up" } else { "down" });
                    return app.key(&key);
                }
                self.transcript.scroll(steps * WHEEL);
            }
        }
        true
    }

    fn key(&mut self, key: &Key, app: &mut App<'_>) -> bool {
        if app.resume.is_some() || app.picker.is_some() {
            return app.key(key);
        }
        match key.to_string().as_str() {
            "page_up" => self.transcript.page(-1),
            "page_down" => self.transcript.page(1),
            "ctrl+o" => self.transcript.toggle_all(app),
            "ctrl+z" | "ctrl+_" => app.composer.undo(),
            "up" if self.move_caret(-1, app) => {}
            "down" if self.move_caret(1, app) => {}
            _ => return app.key(key),
        }
        true
    }

    /// Moves the caret to another row as drawn. Returns whether there is one.
    fn move_caret(&self, by: isize, app: &mut App<'_>) -> bool {
        let text = app.composer.text();
        // Keys may arrive faster than they are drawn.
        let rows = field::rows(text, self.field_area.width as usize);
        let (row, column) = field::place(text, &rows, app.composer.caret());
        let to = row.checked_add_signed(by).filter(|&to| to < rows.len());
        if let Some(to) = to {
            let at = field::offset(text, &rows, to, column);
            app.composer.put_caret(at);
        }
        to.is_some()
    }

    fn click(&mut self, click: Click, at: Position, app: &mut App<'_>) -> bool {
        match click {
            Click::Nothing => {}
            Click::TogglePicker => app.toggle_picker(),
            Click::ClosePicker => app.picker = None,
            Click::Pick(row) => app.pick(row),
            Click::CycleEffort => app.chat.cycle_effort(),
            Click::Submit if app.is_busy() => app.stop(),
            Click::Submit => return app.send_draft(),
            Click::Resume(action) => app.resume_act(action),
            Click::Fold(fold) => self.transcript.toggle(fold, app),
            Click::Open(url) => open_browser(&url),
            Click::Text => {
                let row = self.field_top + usize::from(at.y - self.field_area.y);
                let column = usize::from(at.x - self.field_area.x);
                let text = app.composer.text();
                // It may have changed since it was drawn.
                let rows = field::rows(text, self.field_area.width as usize);
                let at = field::offset(text, &rows, row.min(rows.len() - 1), column);
                app.composer.put_caret(at);
            }
        }
        true
    }

    fn draw(&mut self, frame: &mut Frame<'_>, app: &App<'_>) {
        self.clicks.clear();
        let all = frame.area();
        if all.width < MIN_WIDTH || all.height < MIN_HEIGHT {
            let line = Line::raw("Too small");
            frame.buffer_mut().set_line(0, 0, &line, all.width);
            return;
        }
        let width = (all.width - 2).min(MAX_WIDTH);
        let body = Rect {
            x: (all.width - width) / 2,
            width,
            ..all
        };
        // As wide as the composer's text.
        let column = Rect {
            x: body.x + 2,
            width: width - 4,
            ..body
        };
        self.transcript.update(app, usize::from(column.width));

        let composer = self.draw_composer(frame, app, body);
        let notice = app.notice.as_deref().map_or(Vec::new(), |notice| {
            markdown::render(notice, usize::from(column.width), PLAIN)
        });
        let notice_height = notice.len().min(usize::from(composer.y / 2)) as u16;
        let notice_area = Rect {
            y: composer.y - notice_height,
            height: notice_height,
            ..column
        };
        let status = notice_area.y - 1;
        let view = Rect {
            y: 0,
            height: status,
            ..column
        };
        let buffer = frame.buffer_mut();
        let (rows, below) = self.transcript.show(usize::from(view.height));
        draw_rows(buffer, view, rows, &mut self.clicks);
        draw_rows(buffer, notice_area, notice.iter(), &mut self.clicks);
        self.draw_status(
            buffer,
            app,
            Rect {
                y: status,
                height: 1,
                ..column
            },
            below,
        );

        if let Some(marked) = app.picker {
            self.draw_picker(frame, app, marked, composer);
        }
        if let Some(resume) = &app.resume {
            self.draw_resume(frame, resume);
        }
    }

    /// What is going on, and whether there is more below.
    fn draw_status(&mut self, buffer: &mut Buffer, app: &App<'_>, area: Rect, below: usize) {
        if app.is_busy() {
            let compacting = app.compacting.is_some();
            let (label, count) = if compacting {
                ("Compacting the chat", app.chat.compactions.len())
            } else {
                ("Working", app.chat.turns.len())
            };
            let now = (compacting, count);
            let began = match self.working {
                Some((what, began)) if what == now => began,
                _ => Instant::now(),
            };
            self.working = Some((now, began));
            let time = began.elapsed();
            let x = put(buffer, area, spinner(time), Style::new().fg(Color::Cyan));
            put(
                buffer,
                after(area, x),
                &format!(" {label} {}", elapsed(time)),
                DIM,
            );
        } else {
            self.working = None;
        }
        if below > 0 {
            let more = format!("↓ {below} more");
            put(buffer, end_of(area, width(&more)), &more, DIM);
        }
    }

    /// Draws the composer at the bottom of `body`, and returns where it is.
    fn draw_composer(&mut self, frame: &mut Frame<'_>, app: &App<'_>, body: Rect) -> Rect {
        let text = app.composer.text();
        // The caret needs a cell after the last character.
        let room = usize::from(body.width - 4) - 1;
        let rows = field::rows(text, room);
        let ghost = match app.shown_suggestion() {
            Some(guess) => format!("{guess}  ⇥"),
            None => "Message".to_owned(),
        };
        let ghost = if text.is_empty() {
            wrap(&[Piece::new(ghost, DIM)], room, Break::Words)
        } else {
            Vec::new()
        };
        let most = MAX_LINES.min(usize::from(body.height / 3)).max(1);
        let height = rows.len().max(ghost.len()).min(most);
        let (row, column) = field::place(text, &rows, app.composer.caret());
        let last_top = rows.len().saturating_sub(height);
        let top = self.field_top.clamp((row + 1).saturating_sub(height), row);
        self.field_top = top.min(last_top);

        let area = Rect {
            y: body.height - height as u16 - 2,
            height: height as u16 + 2,
            ..body
        };
        self.field_area = Rect {
            x: area.x + 2,
            y: area.y + 1,
            width: room as u16,
            height: height as u16,
        };
        let buffer = frame.buffer_mut();
        let block = Block::bordered().border_type(BorderType::Rounded);
        block.border_style(DIM).render(area, buffer);
        for (y, range) in rows
            .into_iter()
            .skip(self.field_top)
            .take(height)
            .enumerate()
        {
            // As wide as `field` takes them to be.
            let row = text[range].replace('\t', "    ");
            let line = Rect {
                y: self.field_area.y + y as u16,
                ..self.field_area
            };
            put(buffer, line, &row, PLAIN);
        }
        draw_rows(buffer, self.field_area, ghost.iter(), &mut self.clicks);
        self.clicks.push((self.field_area, Click::Text));
        draw_context(buffer, app, area);
        self.draw_bar(
            buffer,
            app,
            Rect {
                y: area.bottom() - 1,
                height: 1,
                ..area
            },
        );
        if app.resume.is_none() {
            frame.set_cursor_position((
                self.field_area.x + column as u16,
                self.field_area.y + (row - self.field_top) as u16,
            ));
        }
        area
    }

    /// The model, the effort and the rest, on the composer's bottom edge.
    fn draw_bar(&mut self, buffer: &mut Buffer, app: &App<'_>, area: Rect) {
        let mut right = match app.chat.turns.last().and_then(|turn| turn.speed) {
            _ if app.is_busy() => " Stop esc ".to_owned(),
            Some(speed) => format!(" {speed:.0} tok/s "),
            None if app.composer.text().is_empty() => String::new(),
            None => " Send ⏎ ".to_owned(),
        };
        let model = match &app.chat.model {
            Some(model) => model.name.as_str(),
            None if app.loading.is_some() => "Looking for models…",
            None => "No model",
        };
        let (effort, _) = app.shown_effort();
        let mut chips = vec![
            (model.to_owned(), PLAIN, Click::TogglePicker),
            (effort, Style::new().fg(Color::Cyan), Click::CycleEffort),
        ];
        if app.uses_plan() {
            let open = Click::Open(USAGE_URL.into());
            chips.push(("Using ChatGPT plan".to_owned(), DIM, open));
        }
        let inner = Rect {
            x: area.x + 2,
            width: area.width - 4,
            ..area
        };
        let needed: usize = chips.iter().map(|(text, ..)| width(text) + 3).sum();
        if needed + width(&right) > usize::from(inner.width) && !app.is_busy() {
            right.clear();
        }
        let left = Rect {
            width: inner.width - width(&right) as u16,
            ..inner
        };
        let mut x = put(buffer, left, " ", PLAIN);
        for (index, (text, style, click)) in chips.into_iter().enumerate() {
            if index > 0 {
                x = put(buffer, after(left, x), "· ", DIM);
            }
            let from = after(left, x);
            x = put(buffer, from, &format!("{text} "), style);
            let shown = Rect {
                width: (x - from.x).saturating_sub(1),
                ..from
            };
            self.clicks.push((shown, click));
        }
        let end = end_of(inner, width(&right));
        let style = if app.is_busy() {
            Style::new().fg(Color::Red)
        } else {
            DIM
        };
        put(buffer, end, &right, style);
        self.clicks.push((end, Click::Submit));
    }

    /// The models to choose from, over the composer.
    fn draw_picker(&mut self, frame: &mut Frame<'_>, app: &App<'_>, marked: usize, below: Rect) {
        let mut rows: Vec<(&str, &str, String)> = Vec::new();
        for model in &app.catalog.models {
            let from = match model.provider {
                Provider::Server => "local server",
                Provider::ChatGpt => "ChatGPT plan",
            };
            let len = model.context_len.map_or(String::new(), tokens);
            rows.push((&model.name, from, len));
        }
        if app.loading.is_some() && rows.is_empty() {
            rows.push(("Looking for models…", "", String::new()));
        } else if app.account.is_none() && app.loading.is_none() {
            let detail = "use your plan's models";
            rows.push(("Continue with ChatGPT", detail, String::new()));
        }
        let area_width = below.width.min(64);
        let inner = usize::from(area_width - 4);
        let problems = app.catalog.problems.iter();
        let problems: Vec<_> = problems
            .flat_map(|problem| wrap(&[Piece::new(problem, DIM)], inner, Break::Words))
            .collect();
        let most = usize::from(below.y)
            .saturating_sub(2 + problems.len())
            .max(1);
        let shown = rows.len().min(most);
        let height = ((shown + problems.len() + 2) as u16).min(below.y);
        let area = Rect {
            x: below.x,
            y: below.y - height,
            width: area_width,
            height,
        };
        self.clicks.push((frame.area(), Click::ClosePicker));
        self.clicks.push((area, Click::Nothing));
        let buffer = frame.buffer_mut();
        let list = popup(buffer, area, " Model ", "");

        let top = (marked + 1).saturating_sub(shown);
        for (at, (name, from, len)) in rows.iter().enumerate().skip(top).take(shown) {
            let row = Rect {
                y: list.y + (at - top) as u16,
                height: 1,
                ..list
            };
            if row.y >= list.bottom() {
                break;
            }
            let free = inner.saturating_sub(width(from) + width(len) + 4);
            let name = fit(name, free);
            let x = put(buffer, row, &name, BOLD);
            put(buffer, after(row, x + 2), from, DIM);
            put(buffer, end_of(row, width(len)), len, DIM);
            let row = Rect {
                x: area.x + 1,
                width: area.width - 2,
                ..row
            };
            if at == marked {
                buffer.set_style(row, MARKED);
            }
            if at < app.rows() {
                self.clicks.push((row, Click::Pick(at)));
            }
        }
        let rest = Rect {
            y: list.y + shown as u16,
            height: list.height.saturating_sub(shown as u16),
            ..list
        };
        draw_rows(buffer, rest, problems.iter(), &mut self.clicks);
    }

    /// The list of earlier chats, over everything.
    fn draw_resume(&mut self, frame: &mut Frame<'_>, resume: &Resume) {
        let all = frame.area();
        let shown = resume.shown();
        let area_width = (all.width - 2).min(100);
        let height = (shown.len().max(1) as u16)
            .saturating_add(4)
            .min(all.height - 2);
        let area = Rect {
            x: (all.width - area_width) / 2,
            y: (all.height - height) / 3,
            width: area_width,
            height,
        };
        self.clicks.push((all, Click::Resume(Do::Close)));
        self.clicks.push((area, Click::Nothing));
        let keys = if resume.deleting {
            " Delete this chat for good? ⏎ delete · esc keep ".to_owned()
        } else {
            let other = if resume.everywhere {
                "this folder"
            } else {
                "all folders"
            };
            format!(" ⏎ resume · ⇥ {other} · ^D delete · esc close ")
        };
        let buffer = frame.buffer_mut();
        let inner = popup(buffer, area, " Resume ", &keys);

        // The end of the query, which is where the caret is as a rule.
        let query = resume.query.text().replace('\n', " ");
        let line = Rect { height: 1, ..inner };
        if query.is_empty() {
            let hint = if resume.everywhere {
                "Search all chats…".to_owned()
            } else {
                format!("Search chats in {}…", short_path(&resume.folder))
            };
            put(buffer, line, &fit(&hint, usize::from(line.width)), DIM);
        } else {
            put(buffer, line, &query, PLAIN);
        }
        let caret = width(&query[..resume.query.caret()]) as u16;

        let list = Rect {
            y: inner.y + 2,
            height: inner.height.saturating_sub(2),
            ..inner
        };
        if shown.is_empty() {
            put(buffer, list, "No chats", DIM);
        }
        let count = usize::from(list.height);
        let top = (resume.marked + 1).saturating_sub(count);
        let now = SystemTime::now();
        for (at, chat) in shown.iter().enumerate().skip(top).take(count) {
            let row = Rect {
                y: list.y + (at - top) as u16,
                height: 1,
                ..list
            };
            let age = now.duration_since(chat.changed).unwrap_or_default();
            let mut facts = format!("{:>8}  {:>4}", short_size(chat.size), short_age(age));
            if resume.everywhere && list.width > 60 {
                let folder = fit(&short_path(&chat.folder), usize::from(list.width / 3));
                facts.insert_str(0, &folder);
            }
            let free = usize::from(list.width).saturating_sub(width(&facts) + 2);
            let title = fit(naming::without_icon(&chat.title), free);
            let open = resume.current.as_ref() == Some(&chat.path);
            put(buffer, row, &title, if open { BOLD } else { PLAIN });
            put(buffer, end_of(row, width(&facts)), &facts, DIM);
            let row = Rect {
                x: area.x + 1,
                width: area.width - 2,
                ..row
            };
            if at == resume.marked {
                let color = if resume.deleting {
                    Color::Red
                } else {
                    Color::Reset
                };
                buffer.set_style(row, MARKED.fg(color));
            }
            self.clicks.push((row, Click::Resume(Do::Open(at))));
        }
        frame.set_cursor_position((inner.x + caret.min(inner.width - 1), inner.y));
    }
}

/// The context used, as a line along the composer's top edge.
fn draw_context(buffer: &mut Buffer, app: &App<'_>, area: Rect) {
    let Some(len) = app.chat.model.as_ref().and_then(|model| model.context_len) else {
        return;
    };
    let share = (f64::from(app.chat.used) / f64::from(len)).min(1.0);
    let mut label = format!(" {:.0}% of {} ", share * 100.0, tokens(len));
    if !app.chat.compactions.is_empty() {
        label += &format!("×{} ", app.chat.compactions.len());
    }
    let edge = Rect {
        x: area.x + 1,
        width: area.width - 2,
        height: 1,
        ..area
    };
    let label_width = width(&label) as u16 + 1;
    let line = Rect {
        width: edge.width.saturating_sub(label_width),
        ..edge
    };
    let cells = |share: f64| (share * f64::from(line.width)).round() as u16;
    // As in Tern.
    let color = match share {
        0.9.. => Color::Red,
        0.5.. => Color::Yellow,
        _ => Color::Cyan,
    };
    for x in 0..cells(share) {
        put(buffer, after(line, line.x + x), "━", Style::new().fg(color));
    }
    if let Some(at) = app.chat.compact_at() {
        let x = line.x + cells(f64::from(at) / f64::from(len));
        // Where the chat gets compacted.
        put(buffer, after(line, x), "┴", DIM);
    }
    put(buffer, end_of(edge, usize::from(label_width)), &label, DIM);
}

/// Draws an empty box with its title and keys, and returns the room in it.
fn popup(buffer: &mut Buffer, area: Rect, title: &str, keys: &str) -> Rect {
    Clear.render(area, buffer);
    let block = Block::bordered().border_type(BorderType::Rounded);
    block
        .title(Line::styled(title, BOLD))
        .title_bottom(Line::styled(keys, DIM))
        .render(area, buffer);
    Rect {
        x: area.x + 2,
        y: area.y + 1,
        width: area.width - 4,
        height: area.height.saturating_sub(2),
    }
}

fn draw_rows<'a>(
    buffer: &mut Buffer,
    area: Rect,
    rows: impl Iterator<Item = &'a Row>,
    clicks: &mut Vec<(Rect, Click)>,
) {
    for (y, row) in (area.y..area.bottom()).zip(rows) {
        buffer.set_line(area.x, y, &row.line, area.width);
        let line = Rect {
            y,
            height: 1,
            ..area
        };
        if let Some(fold) = row.fold {
            clicks.push((line, Click::Fold(fold)));
        }
        for (columns, url) in &row.links {
            // Models write these, so nothing but pages opens.
            if url.starts_with("https://") || url.starts_with("http://") {
                let link = Rect {
                    x: area.x + columns.start,
                    width: columns.end - columns.start,
                    ..line
                };
                clicks.push((link, Click::Open(url.clone())));
            }
        }
    }
}

/// Writes text in the first row of `area`, and returns the column after it.
fn put(buffer: &mut Buffer, area: Rect, text: &str, style: Style) -> u16 {
    if area.is_empty() {
        return area.x;
    }
    let room = usize::from(area.width);
    // Nothing of what it is written over, as a border may be dim.
    let style = Style::reset().patch(style);
    buffer.set_stringn(area.x, area.y, text, room, style).0
}

/// The part of `area` from column `x` on.
fn after(area: Rect, x: u16) -> Rect {
    let x = x.min(area.right());
    Rect {
        x,
        width: area.right() - x,
        ..area
    }
}

/// The last `cells` of `area`.
fn end_of(area: Rect, cells: usize) -> Rect {
    let width = area.width.min(cells as u16);
    Rect {
        x: area.right() - width,
        width,
        ..area
    }
}
