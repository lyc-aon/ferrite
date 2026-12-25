//! Incremental server-sent-events parser. Yields the `data` payload of each
//! event; `event:` names are ignored because the JSON payload carries `type`.

#[derive(Default)]
pub struct Parser {
    buf: Vec<u8>,
    pos: usize,
    data: Vec<u8>,
}

impl Parser {
    pub fn push(&mut self, chunk: &[u8]) {
        self.buf.drain(..self.pos);
        self.pos = 0;
        self.buf.extend_from_slice(chunk);
    }

    /// Next complete event's data, or `None` until more bytes are pushed.
    pub fn next(&mut self) -> Option<Vec<u8>> {
        while let Some(len) = self.buf[self.pos..].iter().position(|&b| b == b'\n') {
            let line = &self.buf[self.pos..self.pos + len];
            self.pos += len + 1;
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if line.is_empty() {
                if !self.data.is_empty() {
                    return Some(std::mem::take(&mut self.data));
                }
            } else if let Some(value) = line.strip_prefix(b"data:") {
                if !self.data.is_empty() {
                    self.data.push(b'\n');
                }
                self.data
                    .extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_survive_any_chunk_boundary() {
        let raw = "event: a\r\ndata: {\"t\":\"né🦀\"}\r\n\r\n: ping\n\ndata:one\ndata: two\n\n"
            .as_bytes();
        for split in 0..=raw.len() {
            let mut parser = Parser::default();
            let mut events = Vec::new();
            for chunk in [&raw[..split], &raw[split..]] {
                parser.push(chunk);
                while let Some(event) = parser.next() {
                    events.push(String::from_utf8(event).unwrap());
                }
            }
            assert_eq!(events, ["{\"t\":\"né🦀\"}", "one\ntwo"], "split at {split}");
        }
    }
}
