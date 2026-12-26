//! Lays out Markdown as rows.

use super::highlight::highlight;
use super::text::{Break, Piece, Row, width, wrap};
use pulldown_cmark::{Alignment, CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use std::mem;

const DIM: Style = Style::new().add_modifier(Modifier::DIM);
const CODE: Style = Style::new().fg(Color::Cyan);
/// Text gets no narrower than this, however deep the lists.
const MIN_ROOM: usize = 10;
const MIN_COLUMN: usize = 3;
const COLUMN_GAP: usize = 3;

/// Lays out `text` in `room` cells, on top of the style `base`.
pub fn render(text: &str, room: usize, base: Style) -> Vec<Row> {
    let mut writer = Writer {
        room,
        rows: Vec::new(),
        pieces: Vec::new(),
        styles: vec![base],
        link: None,
        marks: Vec::new(),
        lists: Vec::new(),
        gap: false,
        code: None,
        table: None,
    };
    let options =
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    for event in Parser::new_ext(text, options) {
        writer.event(event);
    }
    writer.flush();
    writer.rows
}

/// What a list or quote puts before its rows.
struct Mark {
    first: Option<Piece>,
    rest: Piece,
}

struct Table {
    alignments: Vec<Alignment>,
    rows: Vec<Vec<Vec<Piece>>>,
}

struct Writer {
    room: usize,
    rows: Vec<Row>,
    /// The paragraph, heading or cell being read.
    pieces: Vec<Piece>,
    styles: Vec<Style>,
    link: Option<String>,
    marks: Vec<Mark>,
    /// The next number of each open list, if it is numbered.
    lists: Vec<Option<u64>>,
    /// Whether an empty row comes before the next block.
    gap: bool,
    /// The language and text of the code block being read.
    code: Option<(String, String)>,
    table: Option<Table>,
}

impl Writer {
    fn event(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(text) => match &mut self.code {
                Some((_, code)) => code.push_str(&text),
                None => self.push(&text, self.style()),
            },
            Event::Code(text) => self.push(&text, self.style().patch(CODE)),
            Event::InlineMath(text) | Event::DisplayMath(text) => self.push(&text, self.style()),
            Event::Html(text) | Event::InlineHtml(text) => self.push(&text, self.style()),
            Event::FootnoteReference(name) => self.push(&format!("[{name}]"), self.style()),
            Event::SoftBreak => self.push(" ", self.style()),
            Event::HardBreak => self.push("\n", self.style()),
            Event::Rule => {
                self.flush();
                let rule = Piece::new("─".repeat(self.room()), DIM);
                self.block(vec![Row::new(&[rule])]);
            }
            Event::TaskListMarker(done) => {
                self.push(if done { "☑ " } else { "☐ " }, self.style());
            }
        }
    }

    fn start(&mut self, tag: Tag<'_>) {
        let style = self.style();
        match tag {
            Tag::Heading { level, .. } => {
                self.flush();
                let mut style = style.add_modifier(Modifier::BOLD);
                if level as usize <= 2 {
                    style = style.fg(Color::Blue);
                }
                self.styles.push(style);
            }
            Tag::BlockQuote(_) => {
                self.flush();
                self.space();
                self.marks.push(Mark {
                    first: None,
                    rest: Piece::new("▎ ", DIM),
                });
            }
            Tag::CodeBlock(kind) => {
                self.flush();
                let name = match kind {
                    // As in `rust,ignore` or `ts title="x"`.
                    CodeBlockKind::Fenced(info) => {
                        let mut words = info.split([',', ' ', '{']);
                        words.next().unwrap_or_default().to_owned()
                    }
                    CodeBlockKind::Indented => String::new(),
                };
                self.code = Some((name, String::new()));
            }
            Tag::List(first) => {
                self.flush();
                self.lists.push(first);
            }
            Tag::Item => {
                self.flush();
                let mark = match self.lists.last_mut() {
                    Some(Some(number)) => {
                        *number += 1;
                        format!("{}. ", *number - 1)
                    }
                    _ => "• ".to_owned(),
                };
                self.space();
                self.marks.push(Mark {
                    rest: Piece::new(" ".repeat(width(&mark)), Style::new()),
                    first: Some(Piece::new(mark, DIM)),
                });
            }
            Tag::Table(alignments) => {
                self.flush();
                self.table = Some(Table {
                    alignments,
                    rows: Vec::new(),
                });
            }
            Tag::TableHead => {
                self.new_row();
                self.styles.push(style.add_modifier(Modifier::BOLD));
            }
            Tag::TableRow => self.new_row(),
            Tag::Emphasis => self.styles.push(style.add_modifier(Modifier::ITALIC)),
            Tag::Strong => self.styles.push(style.add_modifier(Modifier::BOLD)),
            Tag::Strikethrough => self.styles.push(style.add_modifier(Modifier::CROSSED_OUT)),
            Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. } => {
                let style = style.fg(Color::Blue).add_modifier(Modifier::UNDERLINED);
                self.styles.push(style);
                self.link = Some(dest_url.into_string());
            }
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph | TagEnd::HtmlBlock => {
                self.flush();
                self.gap = true;
            }
            TagEnd::Heading(_) => {
                self.flush();
                self.styles.pop();
                self.gap = true;
            }
            TagEnd::BlockQuote(_) => {
                self.flush();
                self.marks.pop();
                self.gap = true;
            }
            TagEnd::CodeBlock => {
                if let Some((name, code)) = self.code.take() {
                    let pieces = highlight(&name, code.trim_end_matches('\n'));
                    let indent = [Piece::new("  ", Style::new())];
                    let rows = wrap(&pieces, self.room() - 2, Break::Anywhere);
                    self.block(rows.into_iter().map(|row| row.behind(&indent)).collect());
                }
            }
            TagEnd::List(_) => {
                self.lists.pop();
                self.gap |= self.lists.is_empty();
            }
            TagEnd::Item => {
                self.flush();
                // An item with nothing in it.
                if self.marks.last().is_some_and(|mark| mark.first.is_some()) {
                    self.emit(vec![Row::default()]);
                }
                self.marks.pop();
            }
            TagEnd::TableCell => {
                let cell = mem::take(&mut self.pieces);
                if let Some(row) = self.table.as_mut().and_then(|table| table.rows.last_mut()) {
                    row.push(cell);
                }
            }
            TagEnd::TableHead => {
                self.styles.pop();
            }
            TagEnd::Table => {
                if let Some(table) = self.table.take() {
                    self.block(table.layout(self.room()));
                }
            }
            TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough => {
                self.styles.pop();
            }
            TagEnd::Link | TagEnd::Image => {
                self.styles.pop();
                let Some(url) = self.link.take() else { return };
                let named = self.pieces.last().is_none_or(|piece| piece.text != url);
                if named && url.starts_with("http") {
                    let mut piece = Piece::new(format!(" ({url})"), DIM);
                    piece.link = Some(url.into());
                    self.pieces.push(piece);
                }
            }
            _ => {}
        }
    }

    fn style(&self) -> Style {
        self.styles.last().copied().unwrap_or_default()
    }

    fn push(&mut self, text: &str, style: Style) {
        let mut piece = Piece::new(text, style);
        piece.link = self.link.as_deref().map(Into::into);
        self.pieces.push(piece);
    }

    fn new_row(&mut self) {
        if let Some(table) = &mut self.table {
            table.rows.push(Vec::new());
        }
    }

    /// The cells left beside the marks.
    fn room(&self) -> usize {
        let marks = self.marks.iter().map(|mark| width(&mark.rest.text));
        self.room.saturating_sub(marks.sum()).max(MIN_ROOM)
    }

    /// Lays out the text read so far, if any.
    fn flush(&mut self) {
        let pieces = mem::take(&mut self.pieces);
        if !pieces.is_empty() {
            self.emit(wrap(&pieces, self.room(), Break::Words));
        }
    }

    /// Adds rows that stand apart from what follows.
    fn block(&mut self, rows: Vec<Row>) {
        self.emit(rows);
        self.gap = true;
    }

    /// Adds the empty row that is due, with the marks there are by now.
    fn space(&mut self) {
        if mem::take(&mut self.gap) && !self.rows.is_empty() {
            let marks: Vec<_> = self.marks.iter().map(|mark| mark.rest.clone()).collect();
            self.rows.push(Row::new(&marks));
        }
    }

    fn emit(&mut self, rows: Vec<Row>) {
        self.space();
        for row in rows {
            let marks = self.marks.iter_mut();
            let marks = marks.map(|mark| mark.first.take().unwrap_or_else(|| mark.rest.clone()));
            let row = row.behind(&marks.collect::<Vec<_>>());
            self.rows.push(row);
        }
    }
}

impl Table {
    fn layout(self, room: usize) -> Vec<Row> {
        let columns = self.alignments.len();
        let len = |cell: &Vec<Piece>| cell.iter().map(|piece| width(&piece.text)).sum::<usize>();
        let mut widths = vec![MIN_COLUMN; columns];
        for row in &self.rows {
            for (width, cell) in widths.iter_mut().zip(row) {
                *width = len(cell).max(*width);
            }
        }
        // Take from the widest until it fits.
        let room = room.saturating_sub(COLUMN_GAP * columns.saturating_sub(1));
        let mut excess = widths.iter().sum::<usize>().saturating_sub(room);
        while excess > 0
            && let Some(widest) = widths.iter_mut().max()
            && *widest > MIN_COLUMN
        {
            *widest -= 1;
            excess -= 1;
        }

        let mut rows = Vec::new();
        for (index, row) in self.rows.iter().enumerate() {
            let cells = row.iter().zip(&widths);
            let cells: Vec<_> = cells
                .map(|(cell, &width)| wrap(cell, width, Break::Words))
                .collect();
            for line in 0..cells.iter().map(Vec::len).max().unwrap_or(0) {
                let mut joined = Row::default();
                // From the right, as each goes before what is there.
                for (column, cell) in cells.iter().enumerate().rev() {
                    let part = cell.get(line).cloned().unwrap_or_default();
                    let free = widths[column].saturating_sub(part.line.width());
                    let left = match self.alignments[column] {
                        Alignment::Right => free,
                        Alignment::Center => free / 2,
                        Alignment::Left | Alignment::None => 0,
                    };
                    let mut before = vec![Piece::new(" ".repeat(left), Style::new())];
                    if column > 0 {
                        before.insert(0, Piece::new(" │ ", DIM));
                    }
                    let after = Piece::new(" ".repeat(free - left), Style::new());
                    joined = part.behind(&before).then(&after, joined);
                }
                rows.push(joined);
            }
            if index == 0 {
                let lines: Vec<_> = widths.iter().map(|&width| "─".repeat(width)).collect();
                rows.push(Row::new(&[Piece::new(lines.join("─┼─"), DIM)]));
            }
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::super::text::tests::plain;
    use super::*;

    fn rendered(text: &str, room: usize) -> Vec<String> {
        plain(&render(text, room, Style::new()))
    }

    #[test]
    fn blocks_stand_apart_and_lists_hang() {
        let text = "# Title\nOne\ntwo.\n\n- a list that wraps\n  1. inner\n  2. more\n- b\n-\n\n\
                    > quoted words\n\n```rust\nfn f() {}\n```\nend";
        assert_eq!(
            rendered(text, 14),
            [
                "Title",
                "",
                "One two.",
                "",
                "• a list that",
                "  wraps",
                "  1. inner",
                "  2. more",
                "• b",
                "•",
                "",
                "▎ quoted words",
                "",
                "  fn f() {}",
                "",
                "end",
            ]
        );
    }

    #[test]
    fn loose_lists_keep_their_gaps() {
        assert_eq!(
            rendered("1. one\n\n   more\n\n2. two", 20),
            ["1. one", "", "   more", "", "2. two"]
        );
    }

    #[test]
    fn tables_shrink_to_fit() {
        let table = "| Name | Count |\n|---|--:|\n| a few words | 1 |\n| b | 22 |";
        assert_eq!(
            rendered(table, 40),
            [
                "Name        │ Count",
                "────────────┼──────",
                "a few words │     1",
                "b           │    22",
            ]
        );
        let narrow = rendered(table, 14);
        assert_eq!(narrow[2..4], ["a few  │     1", "words  │"]);
        assert!(narrow.iter().all(|row| width(row) <= 14), "{narrow:?}");
    }

    #[test]
    fn half_written_text_is_fine() {
        for text in [
            "```",
            "```rust\nlet x",
            "| a | b",
            "| a |\n|--",
            "[x](http://",
            "- ",
            "**b",
        ] {
            render(text, 20, Style::new());
        }
        assert_eq!(rendered("```rust\nlet x", 20), ["  let x"]);
    }

    #[test]
    fn links_show_where_they_go() {
        let rows = render("[here](https://x.y) <https://z>", 60, Style::new());
        assert_eq!(plain(&rows), ["here (https://x.y) https://z"]);
        let urls: Vec<_> = rows[0].links.iter().map(|(_, url)| url.as_ref()).collect();
        assert_eq!(urls, ["https://x.y", "https://x.y", "https://z"]);
    }
}
