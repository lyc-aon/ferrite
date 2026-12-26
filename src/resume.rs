//! The sheet to pick an earlier chat from.

use crate::composer::Composer;
use crate::session::{self, Summary};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tern_sdk::Key;

pub struct Resume {
    chats: Vec<Summary>,
    /// The folder ferrite works in, whose chats show first.
    pub folder: PathBuf,
    pub everywhere: bool,
    pub query: Composer,
    /// The marked row of those that show.
    pub marked: usize,
    /// Asking whether to delete the marked chat.
    pub deleting: bool,
    /// The chat already open.
    pub current: Option<PathBuf>,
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
    pub fn shown(&self) -> Vec<&Summary> {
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
            "page_up" => self.marked.saturating_sub(10),
            "page_down" => (self.marked + 10).min(last),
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
}

pub fn short_age(age: Duration) -> String {
    match age.as_secs() / 60 {
        0 => "now".to_owned(),
        minutes @ 1..60 => format!("{minutes}m"),
        minutes @ 60..1440 => format!("{}h", minutes / 60),
        minutes => format!("{}d", minutes / 1440),
    }
}

pub fn short_size(bytes: u64) -> String {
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
