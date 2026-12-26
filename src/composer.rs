//! The message being written: its text, caret, undo and history. Tern draws the
//! field and handles selection itself; elsewhere `tui` does the drawing.

use std::mem;
use tern_sdk::{Key, wire::Edit};

#[derive(Default)]
pub struct Composer {
    text: String,
    /// Caret as a byte offset on a character boundary.
    cursor: usize,
    /// Earlier states, newest last.
    undo: Vec<(String, usize)>,
    /// Whether the last change was typing, which extends its undo step.
    typing: bool,
    /// Sent messages, oldest first.
    history: Vec<String>,
    /// The history entry shown, with the draft it replaced.
    browsing: Option<(usize, String)>,
}

impl Composer {
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The caret in UTF-16 units, as Tern counts.
    pub fn cursor(&self) -> usize {
        self.text[..self.cursor].encode_utf16().count()
    }

    /// The caret as a byte offset.
    pub fn caret(&self) -> usize {
        self.cursor
    }

    /// Moves the caret to a byte offset, which must be between characters.
    pub fn put_caret(&mut self, at: usize) {
        self.move_to(at);
    }

    /// Empties the field and returns the message, remembering it.
    pub fn take(&mut self) -> String {
        let text = mem::take(&mut self.text);
        self.remember(text.clone());
        text
    }

    pub fn remember(&mut self, text: String) {
        let history = mem::take(&mut self.history);
        *self = Self {
            text: mem::take(&mut self.text),
            history,
            ..Self::default()
        };
        self.cursor = self.text.len();
        if self.history.last() != Some(&text) {
            self.history.push(text);
        }
    }

    pub fn clear(&mut self) {
        self.replace(0, self.text.len(), "");
    }

    /// Types `text` at the caret.
    pub fn insert(&mut self, text: &str) {
        self.replace(self.cursor, self.cursor, text);
    }

    /// Applies an editing key. Returns whether it was one.
    pub fn key(&mut self, key: &Key) -> bool {
        let end = self.text.len();
        let chord = key.to_string();
        match chord.as_str() {
            "shift+enter" | "alt+enter" | "ctrl+j" => self.insert("\n"),
            "paste" => {
                let text = key.text.as_deref().unwrap_or_default();
                let text = text.replace("\r\n", "\n").replace('\r', "\n");
                self.insert(&text);
            }
            "backspace" | "shift+backspace" => self.replace(self.left(), self.cursor, ""),
            "delete" => self.replace(self.cursor, self.right(), ""),
            "alt+backspace" | "ctrl+w" => self.replace(self.word_left(), self.cursor, ""),
            "alt+delete" | "alt+d" => self.replace(self.cursor, self.word_right(), ""),
            "ctrl+u" | "meta+backspace" => self.replace(self.line_start(), self.cursor, ""),
            "ctrl+k" => self.replace(self.cursor, self.line_end(), ""),
            "left" | "ctrl+b" => self.move_to(self.left()),
            "right" | "ctrl+f" => self.move_to(self.right()),
            "alt+left" | "ctrl+left" | "alt+b" => self.move_to(self.word_left()),
            "alt+right" | "ctrl+right" | "alt+f" => self.move_to(self.word_right()),
            "home" | "ctrl+a" => self.move_to(self.line_start()),
            "end" | "ctrl+e" => self.move_to(self.line_end()),
            "ctrl+home" => self.move_to(0),
            "ctrl+end" => self.move_to(end),
            // Tern moves between drawn lines itself; these arrive only at the
            // first and last one.
            "up" | "ctrl+p" => self.browse(-1),
            "down" | "ctrl+n" => self.browse(1),
            _ => match key.typed() {
                Some(text) => self.type_text(text),
                None => return false,
            },
        }
        true
    }

    /// Applies a native edit, unless the text changed since Tern saw it.
    pub fn edit(&mut self, edit: &Edit) {
        if edit.len != self.text.encode_utf16().count() {
            return;
        }
        let (from, to) = (self.byte(edit.from), self.byte(edit.to));
        if from != to || !edit.text.is_empty() {
            self.replace(from, to, &edit.text);
        }
        self.move_to(self.byte(edit.cursor));
    }

    pub fn undo(&mut self) {
        if let Some((text, cursor)) = self.undo.pop() {
            self.text = text;
            self.cursor = cursor;
            self.typing = false;
        }
    }

    /// Typing joins the undo step before it; a space starts a new one.
    fn type_text(&mut self, text: &str) {
        if self.typing && text != " " {
            self.text.insert_str(self.cursor, text);
            self.cursor += text.len();
        } else {
            self.replace(self.cursor, self.cursor, text);
            self.typing = true;
        }
    }

    fn replace(&mut self, from: usize, to: usize, text: &str) {
        if from == to && text.is_empty() {
            return;
        }
        self.undo.push((self.text.clone(), self.cursor));
        self.text.replace_range(from..to, text);
        self.cursor = from + text.len();
        self.typing = false;
    }

    fn move_to(&mut self, cursor: usize) {
        self.cursor = cursor;
        self.typing = false;
    }

    fn browse(&mut self, step: isize) {
        let (at, draft) = match self.browsing.take() {
            Some(state) => state,
            None => (self.history.len(), self.text.clone()),
        };
        let to = at.saturating_add_signed(step).min(self.history.len());
        if to != at {
            let text = self.history.get(to).unwrap_or(&draft).clone();
            self.replace(0, self.text.len(), &text);
        }
        if to < self.history.len() {
            self.browsing = Some((to, draft));
        }
    }

    fn byte(&self, utf16: usize) -> usize {
        let mut units = 0;
        for (at, c) in self.text.char_indices() {
            if units >= utf16 {
                return at;
            }
            units += c.len_utf16();
        }
        self.text.len()
    }

    fn left(&self) -> usize {
        let before = self.text[..self.cursor].char_indices().next_back();
        before.map_or(0, |(at, _)| at)
    }

    fn right(&self) -> usize {
        let next = self.text[self.cursor..].chars().next();
        self.cursor + next.map_or(0, char::len_utf8)
    }

    fn word_left(&self) -> usize {
        let before = self.text[..self.cursor].trim_end();
        let space = before.char_indices().rfind(|(_, c)| c.is_whitespace());
        space.map_or(0, |(at, c)| at + c.len_utf8())
    }

    fn word_right(&self) -> usize {
        let after = &self.text[self.cursor..];
        let word = after.len() - after.trim_start().len();
        let end = after[word..].find(char::is_whitespace);
        self.cursor + end.map_or(after.len(), |end| word + end)
    }

    fn line_start(&self) -> usize {
        self.text[..self.cursor].rfind('\n').map_or(0, |at| at + 1)
    }

    fn line_end(&self) -> usize {
        let end = self.text[self.cursor..].find('\n');
        end.map_or(self.text.len(), |at| self.cursor + at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn press(composer: &mut Composer, keys: &[&str]) {
        for name in keys {
            let mut key = Key::named(name.rsplit('+').next().unwrap());
            key.ctrl = name.starts_with("ctrl+");
            key.alt = name.starts_with("alt+");
            if name.chars().count() == 1 {
                key.text = Some((*name).into());
            } else if *name == "space" {
                key.text = Some(" ".into());
            }
            assert!(composer.key(&key), "{name} did nothing");
        }
    }

    #[test]
    fn edits_around_wide_characters() {
        let mut composer = Composer::default();
        press(&mut composer, &["a", "🦀", "é", "space", "b"]);
        assert_eq!(composer.cursor(), 6);
        press(
            &mut composer,
            &["alt+backspace", "backspace", "left", "backspace"],
        );
        assert_eq!((composer.text(), composer.cursor()), ("aé", 1));
    }

    #[test]
    fn native_edits_use_utf16_and_ignore_stale_text() {
        let mut composer = Composer::default();
        press(&mut composer, &["🦀", "a", "b"]);
        let mut edit = Edit {
            from: 2,
            to: 3,
            text: "XY".into(),
            cursor: 4,
            len: 4,
            ..Edit::default()
        };
        composer.edit(&edit);
        assert_eq!((composer.text(), composer.cursor()), ("🦀XYb", 4));
        edit.len = 4;
        composer.edit(&edit);
        assert_eq!(composer.text(), "🦀XYb");
        composer.undo();
        assert_eq!(composer.text(), "🦀ab");
    }

    #[test]
    fn history_returns_to_the_draft() {
        let mut composer = Composer::default();
        for sent in ["1", "2"] {
            press(&mut composer, &[sent]);
            assert_eq!(composer.take(), sent);
        }
        press(&mut composer, &["d", "up"]);
        assert_eq!(composer.text(), "2");
        press(&mut composer, &["up", "up"]);
        assert_eq!(composer.text(), "1");
        press(&mut composer, &["down", "down", "down"]);
        assert_eq!(composer.text(), "d");
    }
}
