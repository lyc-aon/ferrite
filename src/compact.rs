//! Compaction: the model writes a note that stands in for the older part of
//! the chat.

use crate::backend::{Backends, Effort, Message, Model, Prompt, Role, TooLong};
use anyhow::{Result, ensure};
use serde_json::Value;

/// Never cut the chat into pieces smaller than this, in bytes.
const MIN_PIECE: usize = 4_000;
/// Assumed for models that do not say.
const CONTEXT_LEN: u32 = 32_768;

/// Everything needed to write the note, independent of the chat it came from.
pub struct Compact {
    pub model: Model,
    /// Asks for the note at the end of the chat itself: fast, as the server
    /// has read all of it before. `None` when that would not fit.
    pub handoff: Option<Value>,
    /// The note that already stands in for what came before `text`.
    pub earlier: Option<String>,
    /// What to replace, written out.
    pub text: String,
}

/// Room for a note, in tokens.
pub fn note_tokens(model: &Model) -> u32 {
    (model.context_len.unwrap_or(CONTEXT_LEN) / 8).min(8_192)
}

/// The request that ends a handoff.
pub fn handoff_prompt(model: &Model) -> String {
    format!(
        "Stop here and write a note that will replace the whole conversation above. {}",
        rules(model)
    )
}

fn rules(model: &Model) -> String {
    format!(
        "You will continue the conversation from this note and the messages after it, so \
         whatever it leaves out is forgotten.\n\n\
         Use these headings, without the ones that would be empty:\n\
         ## Goal\nWhat the user wants.\n\
         ## Preferences\nHow they want things done, and what they ruled out.\n\
         ## Decisions\nWhat was settled, and why.\n\
         ## Done\nWhat was worked out or finished, with the results.\n\
         ## Open\nUnanswered questions and what comes next.\n\
         ## Details\nEvery other fact, however small: names, numbers, dates, places, paths, \
         commands, code, and what the user said about themselves.\n\n\
         Copy names, numbers and code exactly. Where something changed, give the latest \
         state. Keep everything from an earlier note that still holds. Only record what was \
         said: add no advice, and neither answer nor continue the conversation. Write in \
         its language, in at most {} words, and reply with nothing but the note.",
        // A word takes one to two tokens.
        note_tokens(model) / 2
    )
}

impl Compact {
    /// Writes the note.
    pub async fn run(self, backends: &Backends) -> Result<String> {
        let replaced = self.text.len() + self.earlier.as_ref().map_or(0, String::len);
        if let Some(body) = &self.handoff
            && let Ok(note) = self.write(backends, body).await
            && note.len() < replaced
        {
            return Ok(note);
        }
        let note = self.in_pieces(backends).await?;
        ensure!(
            note.len() < replaced,
            "the summary came out no shorter than the chat"
        );
        Ok(note)
    }

    /// Works through the text piece by piece, updating the note each time, so
    /// it does not matter how long the chat is.
    async fn in_pieces(&self, backends: &Backends) -> Result<String> {
        let room = note_tokens(&self.model);
        let len = self.model.context_len.unwrap_or(CONTEXT_LEN);
        // Besides the piece there are the old note, the new one and the rules.
        let mut size = (len.saturating_sub(2 * room + 1024) as usize * 3).max(MIN_PIECE);
        let mut note = self.earlier.clone().unwrap_or_default();
        let mut rest = self.text.as_str();
        while !rest.is_empty() {
            let (piece, after) = split(rest, size);
            let prompt = format!(
                "Below is part of a conversation between a user and you, the assistant, after \
                 the note on what came before. Write a new note that will replace both. {}\n\n\
                 <note>\n{note}\n</note>\n\n<conversation>\n{piece}\n</conversation>",
                rules(&self.model)
            );
            let body = Backends::body(
                self.model.provider,
                &Prompt {
                    model: &self.model.id,
                    system: None,
                    messages: &[Message {
                        role: Role::User,
                        content: &prompt,
                    }],
                    effort: Effort::Off.on(&self.model),
                    max_tokens: room,
                },
            )?;
            match self.write(backends, &body).await {
                Ok(next) => {
                    note = next;
                    rest = after;
                }
                Err(error) if error.is::<TooLong>() && size > MIN_PIECE => {
                    size = (piece.len() / 2).max(MIN_PIECE);
                }
                Err(error) => return Err(error),
            }
        }
        Ok(note)
    }

    async fn write(&self, backends: &Backends, body: &Value) -> Result<String> {
        let mut stream = backends.stream(self.model.provider, body).await?;
        let (note, cut_off) = stream.text().await?;
        ensure!(!cut_off, "the summary ran past its length limit");
        let note = note.trim();
        ensure!(!note.is_empty(), "the model wrote no summary");
        Ok(note.to_owned())
    }
}

/// Splits off at most `size` bytes, after a line break if there is one in the
/// second half.
fn split(text: &str, size: usize) -> (&str, &str) {
    if text.len() <= size {
        return (text, "");
    }
    let end = text.floor_char_boundary(size);
    let line = text[..end].rfind('\n').map(|at| at + 1);
    text.split_at(line.filter(|&at| at > size / 2).unwrap_or(end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{anthropic, auth::Auth, backend::Provider, responses};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Runs a compaction against a server whose replies `answer` makes from
    /// the last message of each request.
    async fn run(
        text: String,
        answer: impl Fn(&str) -> Result<String, &'static str> + Send + 'static,
    ) -> (Result<String>, Vec<String>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let asked = Arc::new(Mutex::new(Vec::new()));
        let log = asked.clone();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                let body: Value = loop {
                    socket.read_buf(&mut request).await.unwrap();
                    let text = String::from_utf8_lossy(&request);
                    if let Some((_, body)) = text.split_once("\r\n\r\n")
                        && let Ok(body) = serde_json::from_str(body)
                    {
                        break body;
                    }
                };
                let last = body["messages"].as_array().unwrap().last().unwrap();
                let prompt = last["content"].as_str().unwrap().to_owned();
                let events = match answer(&prompt) {
                    Ok(text) => vec![
                        serde_json::json!({"type": "content_block_delta",
                            "delta": {"type": "text_delta", "text": text}}),
                        serde_json::json!({"type": "message_stop"}),
                    ],
                    Err(message) => {
                        vec![serde_json::json!({"type": "error", "error": {"message": message}})]
                    }
                };
                log.lock().unwrap().push(prompt);
                let events: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
                let reply = format!("HTTP/1.1 200 OK\r\nconnection: close\r\n\r\n{events}");
                socket.write_all(reply.as_bytes()).await.unwrap();
            }
        });
        let http = reqwest::Client::new();
        let auth = Auth::new(http.clone(), String::new(), "/nonexistent".into());
        let backends = Backends {
            server: anthropic::Client::new(http.clone(), &url, None),
            chatgpt: responses::Client::new(http, String::new(), auth),
        };
        let handoff = serde_json::json!({"messages": [{"role": "user", "content": "handoff"}]});
        let compact = Compact {
            model: Model {
                provider: Provider::Server,
                id: "m".into(),
                name: "m".into(),
                context_len: None,
                efforts: vec![Effort::Off],
            },
            handoff: Some(handoff),
            earlier: Some("earlier note".into()),
            text,
        };
        let note = compact.run(&backends).await;
        let asked = asked.lock().unwrap().clone();
        (note, asked)
    }

    const TOO_LONG: &str = "This model's maximum context length is 32768 tokens on this server.";

    #[tokio::test]
    async fn too_long_a_chat_is_summarized_in_pieces() {
        let line = "a line with an é in it\n";
        let text = line.repeat(1_500);
        let (note, asked) = run(text.clone(), |prompt| {
            if prompt == "handoff" || prompt.len() > 20_000 {
                return Err(TOO_LONG);
            }
            let old = prompt.split("<note>\n").nth(1).unwrap();
            Ok(format!("{}+", old.split('\n').next().unwrap()))
        })
        .await;
        let pieces: Vec<_> = asked
            .iter()
            .filter(|prompt| prompt.len() <= 20_000 && *prompt != "handoff")
            .map(|prompt| prompt.split("<conversation>\n").nth(1).unwrap())
            .map(|piece| piece.split("\n</conversation>").next().unwrap())
            .collect();
        // Nothing is lost or read twice, and each note builds on the last.
        assert_eq!(pieces.concat(), text);
        assert!(pieces.len() > 1);
        let marks = "+".repeat(pieces.len());
        assert_eq!(note.unwrap(), format!("earlier note{marks}"));
    }

    #[tokio::test]
    async fn useless_notes_are_refused() {
        let (note, asked) = run(
            "short".into(),
            |_| Ok("a much longer note than that".into()),
        )
        .await;
        assert!(note.unwrap_err().to_string().contains("no shorter"));
        assert_eq!(asked.len(), 2);
        let (note, _) = run("short".into(), |_| Ok("  ".into())).await;
        assert!(note.is_err());
    }
}
