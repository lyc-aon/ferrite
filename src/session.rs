//! Saved chats: one file each, with a line of JSON for everything that
//! happened. Lines are only ever added, so a crash costs at most the last one.

use crate::backend::Provider;
use crate::chat::{Chat, Compaction, Input, Seen, Step, Turn};
use crate::store;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize, de::IgnoredAny};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const FOLDER: &str = "sessions";
/// How many prompts until a model checks again whether the name fits.
const NAME_EVERY: usize = 5;

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Entry<T, C> {
    /// The folder the chat is about. Always first.
    Folder(PathBuf),
    Turn {
        turn: T,
        /// Tokens the conversation took up by then.
        used: u32,
    },
    Compaction(C),
    /// The name a model gave the chat.
    Title(String),
    /// The name the user gave it.
    Renamed(String),
}

type Line = Entry<Turn, Compaction>;

/// The chat's place on disk.
#[derive(Default)]
pub struct Session {
    /// Set once there is something to save. Locked, so that no other ferrite
    /// writes to it.
    file: Option<(PathBuf, File)>,
    pub name: Option<String>,
    /// The user chose the name, so it stays.
    pub own_name: bool,
    /// How many prompts there were when a model last thought about the name.
    named_at: usize,
    saved: Seen,
}

impl Session {
    pub fn path(&self) -> Option<&Path> {
        self.file.as_ref().map(|(path, _)| path.as_path())
    }

    /// Writes what has happened since the last time.
    pub fn save(&mut self, chat: &Chat) -> Result<()> {
        let mut lines = Vec::new();
        while let Some(step) = chat.next_step(&mut self.saved) {
            let entry = match step {
                Step::Turn(_, turn) => Entry::Turn {
                    turn,
                    used: chat.used,
                },
                Step::Compaction(_, compaction) => Entry::Compaction(compaction),
            };
            add_line(&mut lines, &entry)?;
        }
        if lines.is_empty() {
            return Ok(());
        }
        if self.file.is_none() {
            let created = create()?;
            let mut first = Vec::new();
            let folder = std::env::current_dir()?;
            add_line(&mut first, &Entry::<&Turn, &Compaction>::Folder(folder))?;
            if let Some(name) = self.name.clone() {
                add_line(&mut first, &self.name_entry(name))?;
            }
            lines.splice(..0, first);
            self.file = Some(created);
        }
        self.write(&lines)
    }

    /// Whether it is time for a model to think about the name, with this many
    /// prompts in the chat. If so, the next time is a while off.
    pub fn wants_name(&mut self, prompts: usize) -> bool {
        let due = self.name.is_none() || prompts >= self.named_at + NAME_EVERY;
        if due && !self.own_name {
            self.named_at = prompts;
        }
        due && !self.own_name
    }

    /// Sets the name. One from the user (`own`) is never changed again by a
    /// model.
    pub fn set_name(&mut self, name: String, own: bool) -> Result<()> {
        if self.name.as_ref() == Some(&name) && self.own_name == own {
            return Ok(());
        }
        self.own_name = own;
        self.name = Some(name.clone());
        if self.file.is_none() {
            // It goes in with the first turn.
            return Ok(());
        }
        let mut line = Vec::new();
        add_line(&mut line, &self.name_entry(name))?;
        self.write(&line)
    }

    fn name_entry<'a>(&self, name: String) -> Entry<&'a Turn, &'a Compaction> {
        if self.own_name {
            Entry::Renamed(name)
        } else {
            Entry::Title(name)
        }
    }

    fn write(&mut self, lines: &[u8]) -> Result<()> {
        let (path, file) = self.file.as_mut().context("nothing saved yet")?;
        file.write_all(lines)
            .with_context(|| format!("cannot write {}", path.display()))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // Closing would do, but a process started at this very moment may
        // still hold a copy of the file.
        if let Some((_, file)) = &self.file {
            let _ = file.unlock();
        }
    }
}

fn add_line(lines: &mut Vec<u8>, entry: &Entry<&Turn, &Compaction>) -> Result<()> {
    serde_json::to_writer(&mut *lines, entry)?;
    lines.push(b'\n');
    Ok(())
}

fn create() -> Result<(PathBuf, File)> {
    let folder = store::folder(FOLDER)?;
    let mut name = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    loop {
        let path = folder.join(format!("{name}.jsonl"));
        let created = OpenOptions::new()
            .create_new(true)
            .append(true)
            .mode(0o600)
            .open(&path);
        match created {
            Ok(file) => {
                file.lock()?;
                return Ok((path, file));
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => name += 1,
            Err(error) => {
                return Err(error).with_context(|| format!("cannot write {}", path.display()));
            }
        }
    }
}

/// Opens a file no other ferrite has open.
fn open_locked(path: &Path) -> Result<File> {
    let file = OpenOptions::new().read(true).append(true).open(path)?;
    if file.try_lock().is_err() {
        bail!("this chat is open in another ferrite");
    }
    Ok(file)
}

/// A chat read back.
pub struct Loaded {
    pub session: Session,
    pub turns: Vec<Turn>,
    pub compactions: Vec<Compaction>,
    pub used: u32,
    pub folder: PathBuf,
}

impl Loaded {
    /// The model that wrote the last reply.
    pub fn model(&self) -> Option<&(Provider, String)> {
        self.turns.last().map(|turn| &turn.model)
    }
}

pub fn open(path: &Path) -> Result<Loaded> {
    let mut file = open_locked(path)?;
    let mut text = Vec::new();
    file.read_to_end(&mut text)?;
    // A crash can leave half a line at the end.
    let whole = text.iter().rposition(|&byte| byte == b'\n');
    let whole = whole.map_or(0, |at| at + 1);
    if whole < text.len() {
        file.set_len(whole as u64)?;
    }
    let mut loaded = Loaded {
        session: Session::default(),
        turns: Vec::new(),
        compactions: Vec::new(),
        used: 0,
        folder: PathBuf::new(),
    };
    for line in text[..whole].split_inclusive(|&byte| byte == b'\n') {
        let entry: Line = serde_json::from_slice(line)
            .with_context(|| format!("{} is damaged", path.display()))?;
        match entry {
            Entry::Folder(folder) => loaded.folder = folder,
            Entry::Turn { turn, used } => {
                loaded.turns.push(turn);
                loaded.used = used;
            }
            Entry::Compaction(compaction) => {
                loaded.used = compaction.after;
                loaded.compactions.push(compaction);
            }
            Entry::Title(name) => {
                loaded.session.named_at = prompts(&loaded.turns);
                loaded.session.name = Some(name);
            }
            Entry::Renamed(name) => {
                loaded.session.name = Some(name);
                loaded.session.own_name = true;
            }
        }
    }
    ensure!(!loaded.turns.is_empty(), "{} is empty", path.display());
    loaded.session.saved = Seen {
        turns: loaded.turns.len(),
        compactions: loaded.compactions.len(),
    };
    loaded.session.file = Some((path.to_owned(), file));
    Ok(loaded)
}

/// How many prompts there are in `turns`.
pub fn prompts(turns: &[Turn]) -> usize {
    turns.iter().filter(|turn| turn.prompt().is_some()).count()
}

/// Deletes a chat for good.
pub fn delete(path: &Path) -> Result<()> {
    let _file = open_locked(path)?;
    Ok(fs::remove_file(path)?)
}

/// What the list of chats shows.
pub struct Summary {
    pub path: PathBuf,
    pub title: String,
    /// The title and all the user wrote, in lower case, to search in.
    pub text: String,
    pub folder: PathBuf,
    pub changed: SystemTime,
    pub size: u64,
}

/// All saved chats, latest first.
pub fn list() -> Result<Vec<Summary>> {
    let mut found = Vec::new();
    for entry in fs::read_dir(store::folder(FOLDER)?)? {
        let path = entry?.path();
        // One that cannot be read should not hide the others.
        if path.extension().is_some_and(|end| end == "jsonl")
            && let Ok(Some(summary)) = summarize(path)
        {
            found.push(summary);
        }
    }
    found.sort_by_key(|summary| std::cmp::Reverse(summary.changed));
    Ok(found)
}

fn summarize(path: PathBuf) -> Result<Option<Summary>> {
    /// A turn without its bulk.
    #[derive(Deserialize)]
    struct Brief {
        input: Input,
    }
    let data = fs::read(&path)?;
    let (mut folder, mut title) = (None, None);
    let mut prompts = Vec::new();
    for line in data.split(|&byte| byte == b'\n') {
        match serde_json::from_slice::<Entry<Brief, IgnoredAny>>(line) {
            Ok(Entry::Folder(path)) => folder = Some(path),
            Ok(Entry::Title(text) | Entry::Renamed(text)) => title = Some(text),
            Ok(Entry::Turn { turn, .. }) => {
                if let Input::Prompt(prompt) = turn.input {
                    prompts.push(prompt);
                }
            }
            // The last line may be cut short.
            Ok(Entry::Compaction(_)) | Err(_) => {}
        }
    }
    let (Some(folder), Some(first)) = (folder, prompts.first()) else {
        return Ok(None);
    };
    let title = title.unwrap_or_else(|| {
        let line = first.trim().lines().next().unwrap_or_default();
        line.chars().take(100).collect()
    });
    Ok(Some(Summary {
        text: format!("{title}\n{}", prompts.join("\n")).to_lowercase(),
        title,
        folder,
        changed: fs::metadata(&path)?.modified()?,
        size: data.len() as u64,
        path,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Event;
    use crate::chat::tests::chat_with_note;

    #[test]
    fn a_chat_comes_back_as_it_was() {
        let mut chat = chat_with_note();
        let mut session = Session::default();
        session.save(&chat).unwrap();
        session.set_name("A name".into(), false).unwrap();
        let path = session.path().unwrap().to_owned();
        // Nothing new, nothing written; and a live turn is not saved.
        let size = fs::metadata(&path).unwrap().len();
        chat.ask(Input::Prompt("live".into())).unwrap();
        session.save(&chat).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), size);

        let error = open(&path).err().unwrap().to_string();
        assert!(error.contains("another ferrite"), "{error}");
        chat.receive(Ok(Event::Answer("half".into())));
        chat.stop();
        session.save(&chat).unwrap();
        drop(session);

        // As if it had crashed while writing.
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(b"{\"turn\":{\"tur").unwrap();
        drop(file);

        let loaded = open(&path).unwrap();
        assert_eq!(loaded.used, chat.used);
        assert_eq!(loaded.folder, std::env::current_dir().unwrap());
        let mut copy = Chat::new();
        copy.model = chat.model.clone();
        let mut session = loaded.session;
        assert_eq!(session.name.as_deref(), Some("A name"));
        copy.restore(loaded.turns, loaded.compactions, loaded.used);
        assert_eq!(copy.overview(), chat.overview());

        // It goes on in the same file, after the whole lines.
        for chat in [&mut chat, &mut copy] {
            chat.ask(Input::Prompt("more".into())).unwrap();
            chat.receive(Ok(Event::Answer("yes".into())));
            chat.stop();
        }
        session.save(&copy).unwrap();
        drop(session);
        let listed = list().unwrap();
        let summary = listed.iter().find(|summary| summary.path == path).unwrap();
        assert_eq!(summary.title, "A name");
        assert_eq!(summary.text, "a name\nfirst\nsecond\nlive\nmore");
        let loaded = open(&path).unwrap();
        copy.restore(loaded.turns, loaded.compactions, loaded.used);
        assert_eq!(copy.overview(), chat.overview());
        drop(loaded.session);
        delete(&path).unwrap();
        assert!(!path.exists());
    }

    #[test]
    fn the_users_name_stays() {
        let chat = chat_with_note();
        let mut session = Session::default();
        // Before anything is on disk.
        assert!(session.wants_name(1));
        session.set_name("Model's".into(), false).unwrap();
        assert!(!session.wants_name(1 + NAME_EVERY - 1));
        assert!(session.wants_name(1 + NAME_EVERY));
        assert!(!session.wants_name(1 + NAME_EVERY));
        session.set_name("Mine".into(), true).unwrap();
        assert!(!session.wants_name(100));
        session.save(&chat).unwrap();
        let path = session.path().unwrap().to_owned();
        drop(session);
        let mut session = open(&path).unwrap().session;
        assert_eq!(session.name.as_deref(), Some("Mine"));
        assert!(!session.wants_name(100));
        drop(session);
        delete(&path).unwrap();
    }
}
