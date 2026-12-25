//! The sheet to pick an earlier chat from.

use crate::app::Msg;
use crate::composer::Composer;
use crate::session::{self, Summary};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};
use tern_sdk::ui::{
    self, ColumnFormat, Confirm, Icon, PickerAction, PickerColumn, PickerItem, PickerPreview,
    PickerSize,
};
use tern_sdk::{Key, Node};

pub struct Resume {
    chats: Vec<Summary>,
    /// The folder ferrite works in, whose chats show first.
    folder: PathBuf,
    everywhere: bool,
    query: Composer,
    /// The marked row of those that show.
    marked: usize,
    /// Asking whether to delete the marked chat.
    deleting: bool,
    /// The chat already open.
    current: Option<PathBuf>,
}

/// What a key or click asks for.
#[derive(Clone, Debug)]
pub enum Do {
    Mark(usize),
    Open(usize),
    /// Opens the marked one, or deletes it if that is the question.
    Confirm,
    /// Switches between this folder and all.
    Everywhere,
    AskDelete,
    ClearSearch,
    Close,
}

/// What comes of it.
pub enum Outcome {
    Stay,
    Close,
    Open(PathBuf),
}

impl Resume {
    pub fn new(current: Option<&Path>) -> Result<Self> {
        let chats = session::list()?;
        let folder = std::env::current_dir()?;
        Ok(Self {
            // Rather than an empty list.
            everywhere: chats.iter().all(|chat| chat.folder != folder),
            chats,
            folder,
            query: Composer::default(),
            marked: 0,
            deleting: false,
            current: current.map(Path::to_owned),
        })
    }

    /// The chats that match every word of the query.
    fn shown(&self) -> Vec<&Summary> {
        let query = self.query.text().to_lowercase();
        let words: Vec<_> = query.split_whitespace().collect();
        let chats = self.chats.iter().filter(|chat| {
            (self.everywhere || chat.folder == self.folder)
                && words.iter().all(|word| chat.text.contains(word))
        });
        chats.collect()
    }

    pub fn key(&mut self, key: &Key) -> Result<Outcome> {
        let last = self.shown().len().saturating_sub(1);
        let row = match key.to_string().as_str() {
            "enter" => return self.act(Do::Confirm),
            "escape" | "ctrl+c" => return self.act(Do::Close),
            "tab" => return self.act(Do::Everywhere),
            "ctrl+d" => return self.act(Do::AskDelete),
            "up" if self.marked == 0 => last,
            "up" => self.marked - 1,
            "down" if self.marked == last => 0,
            "down" => self.marked + 1,
            "pageup" => self.marked.saturating_sub(10),
            "pagedown" => (self.marked + 10).min(last),
            _ => {
                let before = self.query.text().to_owned();
                self.query.key(key);
                if self.query.text() == before {
                    return Ok(Outcome::Stay);
                }
                0
            }
        };
        self.act(Do::Mark(row))
    }

    pub fn act(&mut self, action: Do) -> Result<Outcome> {
        let deleting = std::mem::take(&mut self.deleting);
        let marked = self.shown().get(self.marked).map(|chat| chat.path.clone());
        match (action, marked) {
            (Do::Mark(row), _) => self.marked = row,
            (Do::Open(row), _) => {
                if let Some(chat) = self.shown().get(row) {
                    return Ok(Outcome::Open(chat.path.clone()));
                }
            }
            (Do::Confirm, Some(path)) if deleting => {
                session::delete(&path)?;
                self.chats.retain(|chat| chat.path != path);
                self.marked = self.marked.min(self.shown().len().saturating_sub(1));
            }
            (Do::Confirm, Some(path)) => return Ok(Outcome::Open(path)),
            (Do::Everywhere, _) => {
                self.everywhere = !self.everywhere;
                self.marked = 0;
            }
            (Do::AskDelete, Some(path)) => self.deleting = self.current != Some(path),
            (Do::ClearSearch, _) => {
                self.query = Composer::default();
                self.marked = 0;
            }
            // The first press only takes back the question.
            (Do::Close, _) if !deleting => return Ok(Outcome::Close),
            _ => {}
        }
        Ok(Outcome::Stay)
    }

    pub fn view(&self) -> Node<Msg> {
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

fn short_age(age: Duration) -> String {
    match age.as_secs() / 60 {
        0 => "now".to_owned(),
        minutes @ 1..60 => format!("{minutes}m"),
        minutes @ 60..1440 => format!("{}h", minutes / 60),
        minutes => format!("{}d", minutes / 1440),
    }
}

fn short_size(bytes: u64) -> String {
    match bytes {
        0..1_000_000 => format!("{:.1}KB", bytes as f64 / 1e3),
        _ => format!("{:.1}MB", bytes as f64 / 1e6),
    }
}

/// The path with `~` for the home folder.
pub fn short_path(path: &Path) -> String {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    match home.and_then(|home| Some(path.strip_prefix(home).ok()?.to_owned())) {
        Some(rest) if rest.as_os_str().is_empty() => "~".to_owned(),
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}
