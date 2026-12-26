//! Styled text, broken into rows that fit the window.

use super::transcript::Fold;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use std::ops::Range;
use std::rc::Rc;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

const TAB: usize = 4;

/// Text in one style.
#[derive(Clone, Debug, Default)]
pub struct Piece {
    pub text: String,
    pub style: Style,
    /// The address it leads to.
    pub link: Option<Rc<str>>,
}

impl Piece {
    pub fn new(text: impl Into<String>, style: Style) -> Self {
        Self {
            text: text.into(),
            style,
            link: None,
        }
    }
}

/// One line on screen, and what clicking it does.
#[derive(Clone, Debug, Default)]
pub struct Row {
    pub line: Line<'static>,
    /// By column.
    pub links: Vec<(Range<u16>, Rc<str>)>,
    pub fold: Option<Fold>,
}

impl Row {
    /// The pieces side by side, however wide that gets.
    pub fn new(pieces: &[Piece]) -> Self {
        let mut row = Self::default();
        let mut at = 0;
        for piece in pieces {
            row.push(piece, &piece.text, &mut at);
        }
        row
    }

    fn push(&mut self, piece: &Piece, text: &str, at: &mut u16) {
        let end = *at + width(text) as u16;
        if let Some(link) = &piece.link {
            self.links.push((*at..end, link.clone()));
        }
        *at = end;
        self.line
            .spans
            .push(Span::styled(text.to_owned(), piece.style));
    }

    /// The row with `prefix` before it.
    pub fn behind(mut self, prefix: &[Piece]) -> Self {
        let shift: usize = prefix.iter().map(|piece| width(&piece.text)).sum();
        for (columns, _) in &mut self.links {
            *columns = columns.start + shift as u16..columns.end + shift as u16;
        }
        let spans = prefix
            .iter()
            .map(|piece| Span::styled(piece.text.clone(), piece.style));
        self.line.spans.splice(..0, spans);
        self
    }

    /// The row with `gap` and then `next` after it.
    pub fn then(mut self, gap: &Piece, next: Self) -> Self {
        let next = next.behind(std::slice::from_ref(gap));
        let shift = self.line.width() as u16;
        let links = next.links.into_iter();
        let links = links.map(|(at, url)| (at.start + shift..at.end + shift, url));
        self.links.extend(links);
        self.line.spans.extend(next.line.spans);
        self
    }
}

/// The cells a grapheme takes up. Control characters are not drawn.
pub fn cells(grapheme: &str) -> usize {
    match grapheme {
        "\t" => TAB,
        _ if grapheme.starts_with(char::is_control) => 0,
        _ => grapheme.width(),
    }
}

pub fn width(text: &str) -> usize {
    text.graphemes(true).map(cells).sum()
}

/// The start of `text` in at most `room` cells, with a mark if it was longer.
pub fn fit(text: &str, room: usize) -> String {
    if width(text) <= room {
        return text.to_owned();
    }
    let mut used = 1;
    let start = text.graphemes(true).take_while(|grapheme| {
        used += cells(grapheme);
        used <= room
    });
    let mut start: String = start.collect();
    if room > 0 {
        start.push('…');
    }
    start
}

/// Where a line that is too long goes on in the next row.
#[derive(Clone, Copy, PartialEq)]
pub enum Break {
    /// After a space if there is one.
    Words,
    /// Right at the edge, as fits code and output.
    Anywhere,
}

/// Breaks text into rows at most `room` cells wide. There is at least one.
pub fn wrap(pieces: &[Piece], room: usize, at: Break) -> Vec<Row> {
    let words = at == Break::Words;
    let mut rows = Vec::new();
    // The piece and cells of each grapheme in the row so far.
    let mut row: Vec<(usize, &str, usize)> = Vec::new();
    let mut used = 0;
    // Where the last word in it begins.
    let mut word = 0;
    // Whether the row goes on from the one before.
    let mut goes_on = false;
    for (index, piece) in pieces.iter().enumerate() {
        for grapheme in piece.text.graphemes(true) {
            if matches!(grapheme, "\n" | "\r\n") {
                rows.push(join(pieces, &row));
                row.clear();
                (used, word, goes_on) = (0, 0, false);
                continue;
            }
            let (text, len) = match grapheme {
                "\t" => {
                    let len = TAB - used % TAB;
                    (&"    "[..len], len)
                }
                _ if grapheme.starts_with(char::is_control) => continue,
                _ => (grapheme, grapheme.width()),
            };
            let space = grapheme == " ";
            if words && space && goes_on && row.is_empty() {
                continue;
            }
            if used + len > room && !row.is_empty() {
                let rest = if !words || space || word == 0 {
                    Vec::new()
                } else {
                    row.split_off(word)
                };
                rows.push(join(pieces, &row));
                row = rest;
                used = row.iter().map(|(_, _, len)| len).sum();
                (word, goes_on) = (0, true);
                if words && space {
                    continue;
                }
            }
            row.push((index, text, len));
            used += len;
            if space {
                word = row.len();
            }
        }
    }
    rows.push(join(pieces, &row));
    rows
}

fn join(pieces: &[Piece], graphemes: &[(usize, &str, usize)]) -> Row {
    let mut row = Row::default();
    let mut at = 0;
    for run in graphemes.chunk_by(|a, b| a.0 == b.0) {
        let text: String = run.iter().map(|(_, text, _)| *text).collect();
        row.push(&pieces[run[0].0], &text, &mut at);
    }
    row
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn plain(rows: &[Row]) -> Vec<String> {
        rows.iter()
            .map(|row| row.line.to_string().trim_end().to_owned())
            .collect()
    }

    fn wrapped(text: &str, room: usize, at: Break) -> Vec<String> {
        plain(&wrap(&[Piece::new(text, Style::new())], room, at))
    }

    #[test]
    fn words_stay_whole_where_they_can() {
        assert_eq!(wrapped("", 5, Break::Words), [""]);
        assert_eq!(
            wrapped("one two  three", 7, Break::Words),
            ["one two", "three"]
        );
        assert_eq!(
            wrapped("a reallylongword", 6, Break::Words),
            ["a", "really", "longwo", "rd"]
        );
        // What the user indented stays so.
        assert_eq!(
            wrapped("if:\n  go on\n", 20, Break::Words),
            ["if:", "  go on", ""]
        );
    }

    #[test]
    fn wide_and_control_characters_count_as_drawn() {
        assert_eq!(wrapped("日本語", 5, Break::Anywhere), ["日本", "語"]);
        assert_eq!(wrapped("a\tb\u{7}\u{1b}c", 80, Break::Anywhere), ["a   bc"]);
        assert_eq!(fit("日本語", 5), "日本…");
        assert_eq!(fit("abc", 3), "abc");
    }

    #[test]
    fn links_follow_their_text() {
        let mut link = Piece::new("see here", Style::new());
        link.link = Some("https://x".into());
        let rows = wrap(&[Piece::new("go ", Style::new()), link], 7, Break::Words);
        assert_eq!(plain(&rows), ["go see", "here"]);
        assert_eq!(rows[0].links[0].0, 3..7);
        let row = rows[1].clone().behind(&[Piece::new("- ", Style::new())]);
        assert_eq!(row.links[0].0, 2..6);
    }
}
