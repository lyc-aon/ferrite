//! Colors code. One rough reading of comments, strings, numbers and words does
//! for all languages; what it does not know stays plain.

use super::text::Piece;
use ratatui::style::{Color, Modifier, Style};

const COMMENT: Style = Style::new().add_modifier(Modifier::DIM);
const STRING: Style = Style::new().fg(Color::Green);
const NUMBER: Style = Style::new().fg(Color::Cyan);
const KEYWORD: Style = Style::new().fg(Color::Magenta);
const FUNCTION: Style = Style::new().fg(Color::Blue);

const KEYWORDS: &str = " abstract and as async await break case catch class const continue crate \
    def default defer del do done elif else end enum esac except export extends extern false fi \
    final finally fn for foreach from func function go guard if impl implements import in \
    interface is lambda let local loop match mod move mut namespace new nil none not null or \
    override package pass private protected protocol pub public raise range ref return self \
    static struct super switch then this throw throws trait true try type typeof union unless \
    unsafe until use using var void where while with yield select insert update delete create \
    table join group order by limit values into set ";

#[derive(Clone, Copy, Default)]
struct Language {
    line_comment: &'static str,
    /// Has `/* */`.
    block_comments: bool,
    /// `'` begins a single character, or something else altogether.
    chars: bool,
    /// Keywords in any case.
    any_case: bool,
    /// Has no keywords or functions, only values.
    data: bool,
}

fn language(name: &str) -> Option<Language> {
    let c = Language {
        line_comment: "//",
        block_comments: true,
        ..Language::default()
    };
    let hash = Language {
        line_comment: "#",
        ..Language::default()
    };
    Some(match name {
        "rust" | "rs" | "c" | "h" | "cpp" | "c++" | "cc" | "hpp" | "java" | "kotlin" | "kt"
        | "swift" | "go" | "cs" | "csharp" | "zig" | "scala" | "objc" => {
            Language { chars: true, ..c }
        }
        "js" | "javascript" | "jsx" | "ts" | "typescript" | "tsx" | "php" | "dart" => c,
        "css" | "scss" | "json" | "jsonc" | "json5" => Language { data: true, ..c },
        "sh" | "bash" | "zsh" | "shell" | "fish" | "python" | "py" | "ruby" | "rb" | "perl"
        | "make" | "makefile" | "dockerfile" | "r" | "elixir" | "nix" => hash,
        "toml" | "yaml" | "yml" | "ini" | "conf" => Language { data: true, ..hash },
        "sql" => Language {
            line_comment: "--",
            block_comments: true,
            any_case: true,
            ..Language::default()
        },
        "lua" | "haskell" | "hs" => Language {
            line_comment: "--",
            ..Language::default()
        },
        _ => return None,
    })
}

pub fn highlight(name: &str, code: &str) -> Vec<Piece> {
    let name = name.to_ascii_lowercase();
    if matches!(name.as_str(), "diff" | "patch") {
        return code.split_inclusive('\n').map(diff_line).collect();
    }
    let Some(language) = language(&name) else {
        return vec![Piece::new(code, Style::new())];
    };
    let mut pieces: Vec<Piece> = Vec::new();
    let mut rest = code;
    let mut before = '\n';
    while let Some(first) = rest.chars().next() {
        let (len, style) = token(rest, first, before, language);
        let (text, after) = rest.split_at(len);
        match pieces.last_mut() {
            Some(last) if last.style == style => last.text.push_str(text),
            _ => pieces.push(Piece::new(text, style)),
        }
        before = text.chars().next_back().unwrap_or(before);
        rest = after;
    }
    pieces
}

/// The length in bytes and the style of the token `rest` begins with.
fn token(rest: &str, first: char, before: char, language: Language) -> (usize, Style) {
    let to = |end: Option<usize>| end.unwrap_or(rest.len());
    let line = to(rest.find('\n'));
    let comment = language.line_comment;
    // `#` is part of a word elsewhere, as in `$#`.
    if rest.starts_with(comment) && (comment != "#" || before.is_whitespace()) {
        return (line, COMMENT);
    }
    if language.block_comments && rest.starts_with("/*") {
        return (to(rest.find("*/").map(|at| at + 2)), COMMENT);
    }
    if let Some(text) = rest.strip_prefix("\"\"\"") {
        return (to(text.find("\"\"\"").map(|at| at + 6)), STRING);
    }
    if matches!(first, '"' | '\'' | '`') {
        // Not a lifetime.
        let string = first != '\'' || !language.chars || {
            let mut next = rest.chars().skip(1);
            next.next() == Some('\\') || next.next() == Some('\'')
        };
        // Only these go on in the next line.
        let limit = if first == '`' { rest.len() } else { line };
        if string && let Some(len) = string_len(&rest[..limit], first) {
            return (len, STRING);
        }
        return (1, Style::new());
    }
    let word = |c: char| c.is_alphanumeric() || c == '_';
    if first.is_ascii_digit() {
        let number = |c: char| word(c) || c == '.';
        return (to(rest.find(|c| !number(c))), NUMBER);
    }
    if word(first) {
        let len = to(rest.find(|c| !word(c)));
        let text = &rest[..len];
        let style = if language.data {
            match text {
                "true" | "false" | "null" => KEYWORD,
                _ => Style::new(),
            }
        } else if is_keyword(text, language.any_case) {
            KEYWORD
        } else if rest[len..].starts_with('(') {
            FUNCTION
        } else {
            Style::new()
        };
        return (len, style);
    }
    (first.len_utf8(), Style::new())
}

/// The length of the string `text` begins with, if it ends there.
fn string_len(text: &str, quote: char) -> Option<usize> {
    let mut escaped = false;
    for (at, c) in text.char_indices().skip(1) {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            _ if c == quote => return Some(at + 1),
            _ => {}
        }
    }
    None
}

fn is_keyword(word: &str, any_case: bool) -> bool {
    let find = |word: &str| {
        let mut at = KEYWORDS.match_indices(word);
        at.any(|(at, _)| {
            let bytes = KEYWORDS.as_bytes();
            bytes[at - 1] == b' ' && bytes[at + word.len()] == b' '
        })
    };
    // Python's are capitalized.
    let lower = any_case || matches!(word, "True" | "False" | "None");
    if lower {
        find(&word.to_ascii_lowercase())
    } else {
        find(word)
    }
}

fn diff_line(line: &str) -> Piece {
    let style = match line.as_bytes().first() {
        Some(b'+') => Style::new().fg(Color::Green),
        Some(b'-') => Style::new().fg(Color::Red),
        Some(b'@') => Style::new().fg(Color::Cyan),
        _ => Style::new(),
    };
    Piece::new(line, style)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn styled(name: &str, code: &str, style: Style) -> Vec<String> {
        let pieces = highlight(name, code);
        let text: String = pieces.iter().map(|piece| piece.text.as_str()).collect();
        assert_eq!(text, code);
        let found = pieces.into_iter().filter(|piece| piece.style == style);
        found.map(|piece| piece.text).collect()
    }

    #[test]
    fn quotes_and_comments_end_where_they_should() {
        let rust = "fn f<'a>(x: &'a str) -> char { '\\'' } // it's\nlet y = \"a // b\"; /* é";
        assert_eq!(styled("rust", rust, STRING), ["'\\''", "\"a // b\""]);
        assert_eq!(styled("rust", rust, COMMENT), ["// it's", "/* é"]);
        assert_eq!(styled("rust", rust, KEYWORD), ["fn", "let"]);
        assert_eq!(styled("sh", "echo $# # it's", COMMENT), ["# it's"]);
        assert_eq!(styled("sql", "SELECT 1", KEYWORD), ["SELECT"]);
        // Still being written.
        assert_eq!(styled("py", "x = \"unfin", STRING), [""; 0]);
        assert_eq!(styled("nonsense", "fn", KEYWORD), [""; 0]);
    }
}
