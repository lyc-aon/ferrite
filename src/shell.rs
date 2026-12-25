//! Runs shell commands for the model.

use crate::tools::{Report, Returned};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::VecDeque;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{ExitStatus, Stdio};
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::net::unix::pipe::Receiver;
use tokio::time::{Instant, MissedTickBehavior, interval, sleep_until, timeout_at};

const TIMEOUT: u64 = 120;
/// How often the user sees new output, and how much of it.
const LIVE_EVERY: Duration = Duration::from_millis(100);
const LIVE_BYTES: usize = 4_000;

#[derive(Deserialize)]
pub struct Bash {
    command: String,
    /// In seconds.
    timeout: Option<u64>,
}

/// Runs a command to its end. Dropping the future stops the command and
/// everything it started.
pub async fn run(args: &Bash, room: usize, report: &impl Fn(Report)) -> Result<Returned> {
    let (reader, writer) = std::io::pipe()?;
    let mut command = std::process::Command::new("bash");
    command
        .args(["-c", &args.command])
        .stdin(Stdio::null())
        .stdout(writer.try_clone()?)
        .stderr(writer)
        // Nobody is there to page through output or answer questions.
        .env("PAGER", "cat")
        .env("GIT_PAGER", "cat")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("TERM", "dumb")
        .env("NO_COLOR", "1");
    // SAFETY: setsid is async-signal-safe and touches no memory.
    unsafe {
        // A session of its own has no terminal, so nothing can draw over the
        // chat or wait there for a password. It also groups what it starts.
        command.pre_exec(|| match libc::setsid() {
            -1 => Err(std::io::Error::last_os_error()),
            _ => Ok(()),
        });
    }
    let mut child = tokio::process::Command::from(command)
        .spawn()
        .context("cannot start bash")?;
    let mut group = Group(child.id().map(|id| id as i32));
    // The command above held the write ends; they are closed by now, so the
    // output ends when the last process using it does.
    let mut output = Receiver::from_owned_fd(reader.into())?;

    let seconds = args.timeout.unwrap_or(TIMEOUT).max(1);
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let mut timed_out = false;
    let mut kept = Kept::new(room);
    let mut chunk = vec![0; 16 * 1024];
    let mut open = true;
    let mut changed = false;
    let mut tick = interval(LIVE_EVERY);
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let status = loop {
        tokio::select! {
            read = output.read(&mut chunk), if open => match read? {
                0 => open = false,
                len => {
                    kept.push(&chunk[..len]);
                    changed = true;
                }
            },
            status = child.wait() => break status?,
            () = sleep_until(deadline), if !timed_out => {
                timed_out = true;
                group.stop();
            }
            _ = tick.tick(), if changed => {
                changed = false;
                report(Report::Live(kept.live()));
            }
        }
    };
    group.0 = None;
    // Take what is left, but do not wait for what runs on in the background.
    let grace = Instant::now() + Duration::from_millis(300);
    while open {
        match timeout_at(grace, output.read(&mut chunk)).await {
            Ok(Ok(len @ 1..)) => kept.push(&chunk[..len]),
            _ => open = false,
        }
    }

    let mut text = kept.text();
    let ending = ending(status, timed_out.then_some(seconds));
    if text.is_empty() && ending.is_none() {
        text = "[no output]".into();
    }
    if let Some(ending) = &ending {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text += &format!("[{ending}]");
    }
    Ok(Returned {
        text,
        failed: ending.is_some(),
        summary: ending.unwrap_or_default(),
    })
}

/// How a command failed, if it did.
fn ending(status: ExitStatus, timed_out: Option<u64>) -> Option<String> {
    if let Some(seconds) = timed_out {
        return Some(format!("timed out after {seconds} s"));
    }
    match (status.code(), status.signal()) {
        (Some(0), _) => None,
        (Some(code), _) => Some(format!("exit code {code}")),
        (None, signal) => Some(format!("killed by signal {}", signal.unwrap_or_default())),
    }
}

/// A command and everything it started. Dropping it stops them.
struct Group(Option<i32>);

impl Group {
    fn stop(&mut self) {
        let Some(id) = self.0.take() else { return };
        // SAFETY: only sends signals.
        unsafe { libc::killpg(id, libc::SIGTERM) };
        // For those that do not listen. A thread, as the runtime may be gone.
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(2));
            // SAFETY: as above.
            unsafe { libc::killpg(id, libc::SIGKILL) };
        });
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Output of any length in bounded space: how it began and how it ended.
struct Kept {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    room: usize,
    left_out: usize,
}

impl Kept {
    fn new(room: usize) -> Self {
        Self {
            head: Vec::new(),
            tail: VecDeque::new(),
            room,
            left_out: 0,
        }
    }

    fn push(&mut self, mut bytes: &[u8]) {
        // Errors tend to come last, so the end gets more room.
        let head = (self.room / 4 - self.head.len()).min(bytes.len());
        self.head.extend_from_slice(&bytes[..head]);
        bytes = &bytes[head..];
        self.tail.extend(bytes);
        let excess = self.tail.len().saturating_sub(self.room / 4 * 3);
        self.tail.drain(..excess);
        self.left_out += excess;
    }

    fn text(&self) -> String {
        let tail: Vec<u8> = self.tail.iter().copied().collect();
        if self.left_out == 0 {
            return clean(&[self.head.as_slice(), &tail].concat());
        }
        // Whole lines, if there are any.
        let head = self.head.iter().rposition(|&byte| byte == b'\n');
        let head = &self.head[..head.map_or(self.head.len(), |at| at + 1)];
        let start = tail.iter().position(|&byte| byte == b'\n');
        let start = start
            .filter(|&at| at + 1 < tail.len())
            .map_or(0, |at| at + 1);
        let left_out = self.left_out + self.head.len() - head.len() + start;
        format!(
            "{}\n[… {left_out} bytes left out …]\n{}",
            clean(head).trim_end_matches('\n'),
            clean(&tail[start..])
        )
    }

    /// The end of it, for the user to watch.
    fn live(&self) -> String {
        let all = self.head.iter().chain(&self.tail);
        let skip = (self.head.len() + self.tail.len()).saturating_sub(LIVE_BYTES);
        clean(&all.skip(skip).copied().collect::<Vec<_>>())
    }
}

/// Turns output into text. Of lines that redraw themselves, as progress bars
/// do, only the last state is kept.
fn clean(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    if !text.contains('\r') {
        return text.into_owned();
    }
    let lines = text.split('\n').map(|line| {
        let line = line.trim_end_matches('\r');
        line.rsplit('\r').next().unwrap_or(line)
    });
    lines.collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    async fn bash(command: &str, timeout: Option<u64>) -> Returned {
        let command = command.to_owned();
        let args = Bash { command, timeout };
        run(&args, 4_000, &|_| {}).await.unwrap()
    }

    fn is_running(id: &str) -> bool {
        // SAFETY: signal 0 only checks.
        unsafe { libc::kill(id.trim().parse().unwrap(), 0) == 0 }
    }

    #[tokio::test]
    async fn returns_output_and_how_it_ended() {
        let both = bash("echo out; echo err >&2; echo more", None).await;
        assert_eq!(both.text, "out\nerr\nmore\n");
        assert!(!both.failed);
        let failed = bash("printf half; exit 3", None).await;
        assert_eq!(failed.text, "half\n[exit code 3]");
        assert!(failed.failed);
        assert_eq!(bash("true", None).await.text, "[no output]");
        assert_eq!(
            bash("printf '1%%\\r50%%\\r100%%\\n'", None).await.text,
            "100%\n"
        );
        // Neither input nor a terminal to wait for.
        let asks = bash("cat; read -r x < /dev/tty", Some(5)).await;
        assert!(
            asks.failed && !asks.text.contains("timed out"),
            "{}",
            asks.text
        );
    }

    #[tokio::test]
    async fn endless_output_keeps_its_ends() {
        let long = bash("seq 1 200000", None).await.text;
        assert!(long.len() < 4_200);
        assert!(long.starts_with("1\n2\n") && long.ends_with("\n199999\n200000\n"));
        let (before, after) = long.split_once("\n[… ").unwrap();
        let after = after.split_once("…]\n").unwrap().1;
        for line in before.lines().chain(after.lines()) {
            line.parse::<u32>().unwrap();
        }
        let endless = bash("yes", Some(1)).await;
        assert!(endless.text.ends_with("\ny\n[timed out after 1 s]"));
    }

    #[tokio::test]
    async fn a_background_process_does_not_hold_it_up() {
        let began = Instant::now();
        let id = bash("sleep 30 & echo $!", None).await.text;
        assert!(began.elapsed() < Duration::from_secs(5));
        assert!(is_running(&id));
        // SAFETY: the process was started above.
        unsafe { libc::kill(id.trim().parse().unwrap(), libc::SIGKILL) };
    }

    #[tokio::test]
    async fn stopping_takes_everything_along() {
        let live = Mutex::new(String::new());
        let args = Bash {
            // Ignores the polite signal, and so does its child.
            command: "trap '' TERM; sleep 30 & echo $!; wait; sleep 30".into(),
            timeout: None,
        };
        let command = async {
            run(&args, 4_000, &|report| {
                if let Report::Live(text) = report {
                    *live.lock().unwrap() = text;
                }
            })
            .await
        };
        let stopped = tokio::time::timeout(Duration::from_secs(1), command).await;
        assert!(stopped.is_err());
        let id = live.lock().unwrap().clone();
        assert!(is_running(&id));
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert!(!is_running(&id));
    }
}
