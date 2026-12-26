//! Keys and the mouse, from the bytes the terminal sends.

use std::time::{Duration, Instant};
use tern_sdk::Key;
use tern_sdk::keys::Decoder;

const MOUSE: &[u8] = b"\x1b[<";
/// How long the rest of an unfinished sequence may take. Then it was the
/// Escape key.
const FLUSH_AFTER: Duration = Duration::from_millis(30);

#[derive(Debug, PartialEq)]
pub enum Event {
    Key(Key),
    /// The left button went down at this column and row.
    Press(u16, u16),
    /// The wheel turned, by this many steps down.
    Wheel(isize),
}

pub struct Reader {
    /// The start of a mouse report.
    held: Vec<u8>,
    keys: Decoder,
    fed: Instant,
}

impl Reader {
    pub fn new() -> Self {
        Self {
            held: Vec::new(),
            keys: Decoder::new(),
            fed: Instant::now(),
        }
    }

    pub fn feed(&mut self, bytes: &[u8]) -> Vec<Event> {
        self.fed = Instant::now();
        let mut held = std::mem::take(&mut self.held);
        held.extend_from_slice(bytes);
        let mut rest = held.as_slice();
        let mut events = Vec::new();
        while let Some(at) = rest.windows(MOUSE.len()).position(|part| part == MOUSE) {
            self.keys(&rest[..at], &mut events);
            let report = &rest[at + MOUSE.len()..];
            let Some(end) = report
                .iter()
                .position(|byte| !matches!(byte, b'0'..=b'9' | b';'))
            else {
                self.held = rest[at..].to_vec();
                return events;
            };
            events.extend(mouse(&report[..end], report[end]));
            rest = &report[end + 1..];
        }
        self.keys(rest, &mut events);
        events
    }

    fn keys(&mut self, bytes: &[u8], events: &mut Vec<Event>) {
        events.extend(self.keys.feed(bytes).into_iter().map(Event::Key));
    }

    /// How long to wait for the rest of a sequence, if there is one.
    pub fn patience(&self) -> Option<Duration> {
        let waits = self.keys.pending() || !self.held.is_empty();
        waits.then(|| FLUSH_AFTER.saturating_sub(self.fed.elapsed()))
    }

    /// Gives up on what is missing, once it has had its time.
    pub fn flush(&mut self) -> Vec<Event> {
        if self.patience() != Some(Duration::ZERO) {
            return Vec::new();
        }
        self.held.clear();
        self.keys.flush().into_iter().map(Event::Key).collect()
    }
}

/// Reads an SGR mouse report. `None` for what does nothing here.
fn mouse(report: &[u8], end: u8) -> Option<Event> {
    let report = str::from_utf8(report).ok()?;
    let mut numbers = report.split(';').map(|number| number.parse::<u16>().ok());
    let (button, x, y) = (numbers.next()??, numbers.next()??, numbers.next()??);
    // Without the modifiers held.
    match (button & !0b11100, end) {
        (0, b'M') => Some(Event::Press(x.checked_sub(1)?, y.checked_sub(1)?)),
        (64, b'M') => Some(Event::Wheel(-1)),
        (65, b'M') => Some(Event::Wheel(1)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouse_reports_and_keys_come_apart() {
        let mut reader = Reader::new();
        let events = reader.feed(b"a\x1b[<0;5;3M\x1b[<0;5;3m\x1b[Z\x1b[<65;1;1M\x1b[<64;1");
        let [Event::Key(a), press, Event::Key(tab), wheel] = events.as_slice() else {
            panic!("{events:?}");
        };
        assert!(a.is("a") && tab.is("shift+tab"));
        assert_eq!((press, wheel), (&Event::Press(4, 2), &Event::Wheel(1)));
        // The rest of a report that came in two parts.
        assert_eq!(reader.feed(b"0;1M"), [Event::Wheel(-1)]);
        assert_eq!(reader.patience(), None);
    }

    #[test]
    fn escape_is_a_key_after_a_while() {
        let mut reader = Reader::new();
        assert_eq!(reader.feed(b"\x1b"), []);
        assert_eq!(reader.flush(), []);
        std::thread::sleep(FLUSH_AFTER);
        assert_eq!(reader.flush(), [Event::Key(Key::named("escape"))]);
    }
}
