//! What the model can do besides talking.

use crate::backend::{Call, Model, Output};
use crate::shell;
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The most one call returns, in bytes.
const MAX_OUTPUT: usize = 50_000;
const MIN_OUTPUT: usize = 2_000;

pub struct Tool {
    pub name: &'static str,
    pub description: &'static str,
    /// The JSON schema of its arguments.
    pub parameters: Value,
}

pub fn all() -> Vec<Tool> {
    vec![
        Tool {
            name: "read",
            description: "Reads a text file, or lists a folder. Lines come numbered as `12: text`; \
                      the numbers are not part of the file. Long files come in parts: the last \
                      line then says which offset to go on from. Read only the parts you need.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File or folder, absolute or relative to the working directory"
                    },
                    "offset": {
                        "type": "integer",
                        "description": "First line to read, counting from 1"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "How many lines to read"
                    }
                },
                "required": ["path"]
            }),
        },
        Tool {
            name: "bash",
            description: "Runs a bash command in the working directory and returns its output, stdout \
                      and stderr together. Every call starts a new shell, so `cd` and variables \
                      do not carry over. There is no input and no terminal. Of long output only \
                      the beginning and the end come back; narrow it down, or write it to a file \
                      and read that. To leave something running, send its output to a file and \
                      end the command with &.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "timeout": {
                        "type": "integer",
                        "description": "Seconds before it is stopped; 120 if left out"
                    }
                },
                "required": ["command"]
            }),
        },
    ]
}

/// What a tool gives back.
pub struct Returned {
    /// For the model.
    pub text: String,
    /// A few words for the user.
    pub summary: String,
    pub failed: bool,
}

/// News of a running call.
pub enum Report {
    /// The end of its output so far.
    Live(String),
    Done(Output),
}

/// Runs a reply's calls, in order, reporting on each by its index. Together
/// their output takes at most a quarter of the model's context. Dropping the
/// future stops them.
pub async fn run(calls: &[Call], model: &Model, report: impl Fn(usize, Report)) {
    let room = model.context_len.unwrap_or(32_768) as usize / 4 * 3 / calls.len().max(1);
    let room = room.clamp(MIN_OUTPUT, MAX_OUTPUT);
    for (index, call) in calls.iter().enumerate() {
        let began = Instant::now();
        let returned = run_one(call, room, &|news| report(index, news)).await;
        let returned = returned.unwrap_or_else(|error| Returned {
            text: format!("Error: {error:#}"),
            summary: String::new(),
            failed: true,
        });
        let output = Output {
            text: returned.text,
            summary: returned.summary,
            failed: returned.failed,
            took: began.elapsed(),
        };
        report(index, Report::Done(output));
    }
}

async fn run_one(call: &Call, room: usize, report: &impl Fn(Report)) -> Result<Returned> {
    match call.name.as_str() {
        "read" => {
            let args = arguments(call)?;
            tokio::task::spawn_blocking(move || read(&args, room)).await?
        }
        "bash" => shell::run(&arguments(call)?, room, report).await,
        name => Err(anyhow!("there is no tool called {name}")),
    }
}

fn arguments<T: DeserializeOwned>(call: &Call) -> Result<T> {
    serde_json::from_str(&call.arguments).context("bad arguments")
}

/// What a call does, for the user, and what it does it to.
pub fn describe(call: &Call) -> (&str, String) {
    let (title, argument) = match call.name.as_str() {
        "read" => ("Read", "path"),
        "bash" => ("Run", "command"),
        name => (name, ""),
    };
    // Shown as written if it is not what it should be.
    let target = serde_json::from_str::<Value>(&call.arguments)
        .ok()
        .and_then(|arguments| Some(arguments[argument].as_str()?.to_owned()))
        .unwrap_or_else(|| call.arguments.clone());
    (title, target)
}

#[derive(Deserialize)]
struct Read {
    path: String,
    offset: Option<usize>,
    limit: Option<usize>,
}

fn read(args: &Read, room: usize) -> Result<Returned> {
    let path = resolve(&args.path)?;
    let kind = fs::metadata(&path)
        .with_context(|| path.display().to_string())?
        .file_type();
    if kind.is_dir() {
        return list(&path, room);
    }
    // Devices and pipes may never end.
    ensure!(kind.is_file(), "{} is not a file", path.display());

    let first = args.offset.unwrap_or(1).max(1);
    let end = first.saturating_add(args.limit.unwrap_or(usize::MAX));
    let mut file = BufReader::new(File::open(&path)?);
    let mut text = String::new();
    let mut line = Vec::new();
    let mut number = 0;
    // The first line that no longer fits.
    let mut next = None;
    while file.read_until(b'\n', &mut line)? > 0 {
        number += 1;
        ensure!(!line.contains(&0), "{} is not a text file", path.display());
        if (first..end).contains(&number) && next.is_none() {
            let content = String::from_utf8_lossy(&line);
            let content = content.trim_end_matches(['\n', '\r']);
            if text.len() + content.len() + 8 <= room {
                text += &format!("{number}: {content}\n");
            } else if text.is_empty() {
                let cut = content.floor_char_boundary(room);
                text += &format!("{number}: {}… [line cut]\n", &content[..cut]);
            } else {
                next = Some(number);
            }
        }
        line.clear();
    }
    if number == 0 {
        return Ok(returned("[the file is empty]".into(), "empty".into()));
    }
    ensure!(
        first <= number,
        "{} has only {number} lines",
        path.display()
    );
    let last = next.unwrap_or(end).min(number + 1) - 1;
    let summary = if first == 1 && last == number {
        format!("{number} lines")
    } else {
        format!("lines {first}–{last} of {number}")
    };
    if last < number {
        text += &format!("[{summary}; go on with offset {}]", last + 1);
    }
    Ok(returned(text, summary))
}

fn list(path: &Path, room: usize) -> Result<Returned> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        // Follows links; broken ones have no size.
        entries.push(match fs::metadata(entry.path()) {
            Ok(meta) if meta.is_dir() => format!("{name}/"),
            Ok(meta) => format!("{name}  {} bytes", meta.len()),
            Err(_) => name,
        });
    }
    entries.sort();
    let mut text = String::new();
    let shown = entries
        .iter()
        .take_while(|entry| {
            let fits = text.len() + entry.len() < room;
            if fits {
                text.push_str(entry);
                text.push('\n');
            }
            fits
        })
        .count();
    let summary = match entries.len() {
        0 => return Ok(returned("[the folder is empty]".into(), "empty".into())),
        1 => "1 entry".to_owned(),
        count => format!("{count} entries"),
    };
    if shown < entries.len() {
        text += &format!("[{} more entries]", entries.len() - shown);
    }
    Ok(returned(text, summary))
}

fn returned(text: String, summary: String) -> Returned {
    Returned {
        text,
        summary,
        failed: false,
    }
}

fn resolve(path: &str) -> Result<PathBuf> {
    if path.is_empty() {
        bail!("the path is empty");
    }
    let home = path.strip_prefix('~').filter(|rest| {
        // `~name` is someone else's home; leave it alone.
        rest.is_empty() || rest.starts_with('/')
    });
    Ok(match home {
        Some(rest) => {
            let home = std::env::var_os("HOME").context("HOME is not set")?;
            Path::new(&home).join(rest.trim_start_matches('/'))
        }
        None => PathBuf::from(path),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(path: &Path, offset: Option<usize>, limit: Option<usize>) -> Read {
        Read {
            path: path.to_str().unwrap().to_owned(),
            offset,
            limit,
        }
    }

    fn read(args: &Read, room: usize) -> Result<(String, String)> {
        super::read(args, room).map(|returned| (returned.text, returned.summary))
    }

    #[test]
    fn long_files_come_in_parts_without_gaps() {
        let dir = std::env::temp_dir().join(format!("ferrite-read-{}", std::process::id()));
        fs::create_dir_all(dir.join("sub")).unwrap();
        let file = dir.join("a.txt");
        let lines: Vec<_> = (1..=100).map(|n| format!("é line {n}")).collect();
        fs::write(&file, lines.join("\n")).unwrap();

        let (whole, summary) = read(&at(&file, None, None), MAX_OUTPUT).unwrap();
        assert_eq!(summary, "100 lines");
        let mut parts = String::new();
        let mut offset = 1;
        loop {
            let (part, _) = read(&at(&file, Some(offset), None), 500).unwrap();
            assert!(part.len() < 600);
            let Some((text, rest)) = part.split_once('[') else {
                parts += &part;
                break;
            };
            parts += text;
            let next = rest.rsplit(' ').next().unwrap().trim_end_matches(']');
            offset = next.parse().unwrap();
        }
        assert_eq!(parts, whole);

        let (some, summary) = read(&at(&file, Some(99), Some(1)), 500).unwrap();
        assert_eq!(summary, "lines 99–99 of 100");
        assert!(some.starts_with("99: é line 99\n[") && some.ends_with("offset 100]"));
        assert!(read(&at(&file, Some(101), None), 500).is_err());

        // One line longer than the room, and what is not text at all.
        fs::write(&file, "é".repeat(1_000)).unwrap();
        let (cut, _) = read(&at(&file, None, None), 501).unwrap();
        assert!(cut.ends_with("[line cut]\n") && cut.len() < 600);
        fs::write(&file, b"\x7fELF\0\0").unwrap();
        assert!(read(&at(&file, None, None), 500).is_err());
        fs::write(&file, "").unwrap();
        assert_eq!(read(&at(&file, None, None), 500).unwrap().1, "empty");
        assert!(read(&at(Path::new("/dev/zero"), None, None), 500).is_err());

        let (listing, _) = read(&at(&dir, None, None), 500).unwrap();
        assert_eq!(listing, "a.txt  0 bytes\nsub/\n");
        fs::remove_dir_all(&dir).unwrap();
    }
}
