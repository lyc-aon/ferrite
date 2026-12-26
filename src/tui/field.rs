//! Where the text of the composer lies on screen: Tern works this out for its
//! own window.

use super::text::{cells, width};
use std::ops::Range;
use unicode_segmentation::UnicodeSegmentation;

/// The text broken into rows at most `room` cells wide, as byte ranges. Every
/// character is in one, except line breaks. There is at least one row.
pub fn rows(text: &str, room: usize) -> Vec<Range<usize>> {
    let mut rows = Vec::new();
    let mut start = 0;
    for line in text.split('\n') {
        let end = start + line.len();
        let (mut used, mut word) = (0, start);
        for (at, grapheme) in line.grapheme_indices(true) {
            let at = start_of(line, text) + at;
            let len = cells(grapheme);
            if used + len > room && at > start {
                let next = if word > start { word } else { at };
                rows.push(start..next);
                used = width(&text[next..at]);
                (start, word) = (next, next);
            }
            used += len;
            if grapheme == " " {
                word = at + 1;
            }
        }
        rows.push(start..end);
        start = end + 1;
    }
    rows
}

/// The byte offset of `line`, a part of `text`.
fn start_of(line: &str, text: &str) -> usize {
    line.as_ptr() as usize - text.as_ptr() as usize
}

/// The row and column of the caret at byte `caret`.
pub fn place(text: &str, rows: &[Range<usize>], caret: usize) -> (usize, usize) {
    let row = rows.iter().rposition(|row| row.start <= caret).unwrap_or(0);
    (row, width(&text[rows[row].start..caret]))
}

/// The byte nearest to `column` in `row`.
pub fn offset(text: &str, rows: &[Range<usize>], row: usize, column: usize) -> usize {
    let range = rows[row].clone();
    let mut used = 0;
    let mut last = range.start;
    for (at, grapheme) in text[range.clone()].grapheme_indices(true) {
        last = range.start + at;
        used += cells(grapheme);
        if used > column {
            return last;
        }
    }
    // The end of a row that goes on in the next is the start of that one.
    let goes_on = rows
        .get(row + 1)
        .is_some_and(|next| next.start == range.end);
    if goes_on { last } else { range.end }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_caret_has_a_place_and_back() {
        for text in [
            "",
            "one two three",
            "a\n\nlongerthanthat 日本語 x\n",
            "  \t é",
        ] {
            for room in [4, 7, 40] {
                let rows = rows(text, room);
                assert!(rows.iter().all(|row| width(&text[row.clone()]) <= room));
                for (at, _) in text.grapheme_indices(true).chain([(text.len(), "")]) {
                    let (row, column) = place(text, &rows, at);
                    assert_eq!(offset(text, &rows, row, column), at, "{text:?} {room} {at}");
                }
            }
        }
    }

    #[test]
    fn rows_break_after_words() {
        let text = "one two three\nx";
        let parts: Vec<_> = rows(text, 8).into_iter().map(|row| &text[row]).collect();
        assert_eq!(parts, ["one two ", "three", "x"]);
        assert_eq!(offset(text, &rows(text, 8), 0, 99), 7);
    }
}
