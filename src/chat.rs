//! The conversation: what was said, and what gets sent to the model.

use crate::backend::{Backends, Effort, Event, Message, Model, Prompt, Role, Stream};
use crate::compact::{self, Compact};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::time::{Duration, Instant};

/// Room for the longest reasoning; the hardest effort can pass 7k tokens.
const MAX_REPLY_TOKENS: u32 = 16_384;
const MIN_REPLY_TOKENS: u32 = 1024;

/// Compaction keeps up to this many tokens of the latest turns as they are.
const KEEP_TOKENS: u32 = 20_000;
/// Less than this, in bytes, is not worth compacting.
const MIN_COMPACT: usize = 3_000;
/// How the model is told about a compaction.
const NOTE_INTRO: &str = "This conversation was getting long. You wrote this note to replace its \
                          earlier part:\n\n";
const NOTE_REPLY: &str = "Understood. I'll continue from there.";

/// Estimates tokens on the high side.
fn estimate(bytes: usize) -> u32 {
    (bytes / 3) as u32
}

/// Asks the model to rate a message for [`Effort::Auto`].
fn rating_prompt(message: &str) -> String {
    format!(
        "Rate how much step-by-step reasoning the message below needs before it can be \
         answered well, given the conversation so far. Do not answer the message.\n\n\
         low: greetings, chat, simple facts, rewording, short or routine tasks\n\
         high: explanations with several parts, ordinary coding, moderate math or planning\n\
         max: hard proofs, tricky puzzles, subtle bugs, large designs with many constraints\n\n\
         <message>\n{message}\n</message>\n\n\
         Reply with one word: low, high or max."
    )
}

/// A turn ready to send, independent of the conversation it came from.
pub struct Ask {
    model: Model,
    request: Value,
    /// For [`Effort::Auto`]: the request that rates the message first.
    rating: Option<Value>,
}

impl Ask {
    /// Opens the reply. Also returns the effort, if it was picked here.
    pub async fn send(mut self, backends: &Backends) -> Result<(Stream, Option<Effort>)> {
        let provider = self.model.provider;
        let mut picked = None;
        if let Some(rating) = &self.rating {
            let mut stream = backends.stream(provider, rating).await?;
            let (word, _) = stream.text().await?;
            let effort = parse_rating(&word).on(&self.model);
            Backends::set_effort(provider, &mut self.request, effort);
            picked = Some(effort);
        }
        Ok((backends.stream(provider, &self.request).await?, picked))
    }
}

/// Models may add punctuation or more words; an unclear rating means high.
fn parse_rating(reply: &str) -> Effort {
    let word = reply
        .split(|c: char| !c.is_alphabetic())
        .find(|w| !w.is_empty());
    match word.map(str::to_ascii_lowercase).as_deref() {
        Some("low") => Effort::Low,
        Some("max") => Effort::Max,
        _ => Effort::High,
    }
}

pub struct Chat {
    pub model: Option<Model>,
    pub system: Option<String>,
    /// The level asked for, kept while a model without it runs another.
    wanted: Effort,
    pub turns: Vec<Turn>,
    /// The last one is in effect; it builds on those before.
    pub compactions: Vec<Compaction>,
    /// Tokens the conversation takes up.
    pub used: u32,
}

/// A note that stands in for the older turns.
pub struct Compaction {
    /// What the model sees: the intro and the note.
    message: String,
    /// It replaces the turns before this one.
    until: usize,
    pub before: u32,
    pub after: u32,
}

impl Compaction {
    pub fn note(&self) -> &str {
        &self.message[NOTE_INTRO.len()..]
    }
}

/// A prompt and its reply.
pub struct Turn {
    pub prompt: String,
    pub thoughts: String,
    pub answer: String,
    pub phase: Phase,
    /// How long the model reasoned, once it has stopped.
    pub thought_for: Option<Duration>,
    /// Output speed in tokens per second, once complete.
    pub speed: Option<f32>,
    /// The effort picked for this turn, if it was automatic.
    pub picked: Option<Effort>,
    phase_began: Instant,
    began: Instant,
}

#[derive(Debug, PartialEq)]
pub enum Phase {
    Waiting,
    Thinking,
    Answering,
    Done,
    /// The reply hit a length limit.
    CutOff,
    Stopped,
    Failed(String),
}

impl Phase {
    pub fn is_live(&self) -> bool {
        matches!(self, Self::Waiting | Self::Thinking | Self::Answering)
    }
}

impl Chat {
    pub fn new() -> Self {
        Self {
            model: None,
            system: None,
            wanted: Effort::High,
            turns: Vec::new(),
            compactions: Vec::new(),
            used: 0,
        }
    }

    pub fn clear(&mut self) {
        self.turns.clear();
        self.compactions.clear();
        self.used = 0;
    }

    /// The levels to choose from: those the model has, and auto.
    fn levels(&self) -> Vec<Effort> {
        match &self.model {
            Some(model) => [&[Effort::Auto], model.efforts.as_slice()].concat(),
            None => Effort::ALL.to_vec(),
        }
    }

    /// The level in use.
    pub fn effort(&self) -> Effort {
        match &self.model {
            Some(model) if self.wanted != Effort::Auto => self.wanted.on(model),
            _ => self.wanted,
        }
    }

    /// Sets the effort by name.
    pub fn set_effort(&mut self, name: &str) -> Result<()> {
        let levels = self.levels();
        let Some(&effort) = levels.iter().find(|level| level.name() == name) else {
            let names: Vec<_> = levels.into_iter().map(Effort::name).collect();
            let model = self.model.as_ref().map_or("ferrite", |model| &model.name);
            bail!("no effort level {name}; {model} has {}", names.join(", "));
        };
        self.wanted = effort;
        Ok(())
    }

    /// Moves to the next effort level, from the hardest back to the first.
    pub fn cycle_effort(&mut self) {
        let levels = self.levels();
        let at = levels.iter().position(|&level| level == self.effort());
        self.wanted = levels[at.map_or(0, |at| (at + 1) % levels.len())];
    }

    pub fn is_live(&self) -> bool {
        self.turns.last().is_some_and(|turn| turn.phase.is_live())
    }

    /// Starts a turn and returns what to send for its reply.
    pub fn ask(&mut self, prompt: String) -> Result<Ask> {
        let model = self.model.clone().context("no model chosen; use /model")?;
        let max_tokens = self.reply_budget(&model, &prompt);
        let now = Instant::now();
        self.turns.push(Turn {
            prompt,
            thoughts: String::new(),
            answer: String::new(),
            phase: Phase::Waiting,
            thought_for: None,
            speed: None,
            picked: None,
            phase_began: now,
            began: now,
        });
        let mut messages = self.messages(self.turns.len());
        let request = Backends::body(
            model.provider,
            &Prompt {
                model: &model.id,
                system: self.system.as_deref(),
                messages: &messages,
                // For auto, the rating replaces this.
                effort: self.wanted.on(&model),
                max_tokens,
            },
        )?;
        let mut rating = None;
        if self.wanted == Effort::Auto
            && let Some(last) = self.turns.last()
        {
            // The rest of the conversation stays as it is, so the server can
            // reuse what it has cached of it.
            let prompt = rating_prompt(&last.prompt);
            messages.pop();
            messages.push(Message {
                role: Role::User,
                content: &prompt,
            });
            let effort = Effort::Off.on(&model);
            let body = Prompt {
                model: &model.id,
                system: self.system.as_deref(),
                messages: &messages,
                effort,
                // One word, unless the model cannot help thinking first.
                max_tokens: if effort == Effort::Off { 8 } else { max_tokens },
            };
            rating = Some(Backends::body(model.provider, &body)?);
        }
        Ok(Ask {
            model,
            request,
            rating,
        })
    }

    /// Records the effort picked for the live turn, whose reply starts now.
    pub fn picked(&mut self, effort: Effort) {
        if let Some(turn) = self.turns.last_mut() {
            turn.picked = Some(effort);
            turn.began = Instant::now();
        }
    }

    /// Applies one event, or the error that ended the reply, to the live turn.
    pub fn receive(&mut self, event: Result<Event>) {
        let Some(turn) = self.turns.last_mut() else {
            return;
        };
        match event {
            Ok(Event::Thinking(text)) => {
                turn.enter(Phase::Thinking);
                turn.thoughts.push_str(&text);
            }
            Ok(Event::Answer(text)) => {
                turn.enter(Phase::Answering);
                turn.answer.push_str(&text);
            }
            Ok(Event::Done {
                input_tokens,
                output_tokens,
                reasoning_tokens,
                cut_off,
            }) => {
                turn.enter(if cut_off { Phase::CutOff } else { Phase::Done });
                turn.speed = Some(output_tokens as f32 / turn.began.elapsed().as_secs_f32());
                // Reasoning is not sent back. Where the service does not count
                // it, its share of the text has to do.
                let reasoning = reasoning_tokens.unwrap_or_else(|| {
                    let thoughts = turn.thoughts.len() as f32;
                    let share = thoughts / (thoughts + turn.answer.len() as f32).max(1.0);
                    (output_tokens as f32 * share) as u32
                });
                self.used = input_tokens + output_tokens.saturating_sub(reasoning);
            }
            Err(error) => turn.enter(Phase::Failed(format!("{error:#}"))),
        }
    }

    /// Ends the live turn early, keeping what arrived.
    pub fn stop(&mut self) {
        if let Some(turn) = self.turns.last_mut() {
            turn.enter(Phase::Stopped);
            self.used += estimate(turn.size());
        }
    }

    /// Removes the live turn and returns its prompt.
    pub fn take_back(&mut self) -> Option<String> {
        let turn = self.turns.pop_if(|turn| turn.phase.is_live())?;
        Some(turn.prompt)
    }

    /// The turns the model still sees as they are.
    fn first_turn(&self) -> usize {
        self.compactions.last().map_or(0, |last| last.until)
    }

    /// What the model sees of the turns before `end`: the note on the older
    /// ones, then the others. Turns that failed or produced no answer are left
    /// out: roles must alternate and content may not be empty.
    fn messages(&self, end: usize) -> Vec<Message<'_>> {
        let user = |content| Message {
            role: Role::User,
            content,
        };
        let assistant = |content| Message {
            role: Role::Assistant,
            content,
        };
        let turns = &self.turns[self.first_turn()..end];
        let mut messages = Vec::with_capacity(turns.len() * 2 + 2);
        if let Some(last) = self.compactions.last() {
            messages.extend([user(&last.message), assistant(NOTE_REPLY)]);
        }
        for turn in turns {
            if turn.is_usable() {
                messages.extend([user(&turn.prompt), assistant(&turn.answer)]);
            } else if turn.phase.is_live() {
                messages.push(user(&turn.prompt));
            }
        }
        messages
    }

    /// The size at which the chat gets compacted on its own.
    pub fn compact_at(&self) -> Option<u32> {
        let len = self.model.as_ref()?.context_len?;
        Some(len / 5 * 4)
    }

    /// Whether the chat should be compacted before `prompt` is added to it.
    pub fn is_full(&self, prompt: &str) -> bool {
        // A note and the turns kept beside it take less than a third, so
        // below that a long prompt is what fills it.
        self.compact_at().is_some_and(|limit| {
            self.used + estimate(prompt.len()) > limit && self.used > limit * 5 / 12
        })
    }

    /// Prepares to replace the older turns by a note. Also returns the first
    /// turn to keep. `too_long` says that the chat no longer fits the model.
    pub fn compact(&self, too_long: bool) -> Result<(Compact, usize)> {
        let model = self.model.clone().context("no model chosen; use /model")?;
        let start = self.first_turn();
        let end = self.turns.len() - usize::from(self.is_live());
        let mut keep = KEEP_TOKENS.min(self.used / 4);
        if let Some(len) = model.context_len {
            keep = keep.min(len / 5);
        }
        let mut kept = 0;
        let mut cut = end;
        while cut > start {
            kept += self.turns[cut - 1].size();
            if estimate(kept) > keep {
                break;
            }
            cut -= 1;
        }

        let earlier = self.compactions.last().map(|last| last.note().to_owned());
        let mut text = String::new();
        for turn in self.turns[start..cut]
            .iter()
            .filter(|turn| turn.is_usable())
        {
            text += &format!("User:\n{}\n\nAssistant:\n{}\n\n", turn.prompt, turn.answer);
        }
        ensure!(
            text.len() >= MIN_COMPACT,
            "the chat is too short to compact yet"
        );

        let room = compact::note_tokens(&model);
        // The chat has been this long before, so asking at its end will fit.
        let fits = model
            .context_len
            .is_none_or(|len| self.used + room + 1024 <= len);
        let mut handoff = None;
        if fits && !too_long {
            let prompt = compact::handoff_prompt(&model);
            let mut messages = self.messages(cut);
            messages.push(Message {
                role: Role::User,
                content: &prompt,
            });
            let prompt = Prompt {
                model: &model.id,
                system: self.system.as_deref(),
                messages: &messages,
                effort: Effort::Off.on(&model),
                max_tokens: room,
            };
            handoff = Some(Backends::body(model.provider, &prompt)?);
        }
        let compact = Compact {
            model,
            handoff,
            earlier,
            text,
        };
        Ok((compact, cut))
    }

    /// Puts `note` in place of the turns before `until`.
    pub fn compacted(&mut self, note: &str, until: usize) {
        let size = |chat: &Self| -> usize {
            let messages = chat.messages(chat.turns.len());
            messages.iter().map(|message| message.content.len()).sum()
        };
        let (before, old_size) = (self.used, size(self));
        self.compactions.push(Compaction {
            message: format!("{NOTE_INTRO}{note}"),
            until,
            before,
            after: 0,
        });
        // The next reply brings the real number.
        let share = size(self) as f32 / old_size.max(1) as f32;
        self.used = (before as f32 * share) as u32;
        if let Some(last) = self.compactions.last_mut() {
            last.after = self.used;
        }
    }

    /// Servers reject a request whose input plus `max_tokens` exceeds the
    /// context, so shrink the reply limit as the conversation fills up. The
    /// new prompt is estimated. Some servers hang when it fills up exactly.
    fn reply_budget(&self, model: &Model, prompt: &str) -> u32 {
        let Some(len) = model.context_len else {
            return MAX_REPLY_TOKENS;
        };
        let input = self.used + estimate(prompt.len()) + 256;
        len.saturating_sub(input)
            .clamp(MIN_REPLY_TOKENS, MAX_REPLY_TOKENS)
    }
}

impl Turn {
    /// Whether it can be sent back to the model.
    fn is_usable(&self) -> bool {
        !self.answer.is_empty() && !matches!(self.phase, Phase::Failed(_))
    }

    /// What it adds to the conversation, in bytes.
    fn size(&self) -> usize {
        if self.is_usable() {
            self.prompt.len() + self.answer.len()
        } else {
            0
        }
    }

    fn enter(&mut self, phase: Phase) {
        if self.phase == phase {
            return;
        }
        if self.phase == Phase::Thinking {
            self.thought_for = Some(self.phase_began.elapsed());
        }
        self.phase = phase;
        self.phase_began = Instant::now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Provider;

    fn text(text: &str) -> Result<Event> {
        Ok(Event::Answer(text.into()))
    }

    #[test]
    fn unusable_turns_are_not_sent_back() {
        let mut chat = Chat::new();
        chat.model = Some(Model {
            provider: Provider::Server,
            id: "m".into(),
            name: "m".into(),
            context_len: None,
            efforts: vec![Effort::High],
        });

        chat.ask("fails".into()).unwrap();
        chat.receive(text("partial"));
        chat.receive(Err(anyhow::anyhow!("connection lost")));

        chat.ask("stopped before answering".into()).unwrap();
        chat.stop();

        chat.ask("stopped midway".into()).unwrap();
        chat.receive(text("one two"));
        chat.stop();

        chat.ask("now".into()).unwrap();
        let sent: Vec<_> = chat
            .messages(chat.turns.len())
            .iter()
            .map(|m| m.content)
            .collect();
        assert_eq!(sent, ["stopped midway", "one two", "now"]);
    }

    #[test]
    fn a_note_replaces_the_older_turns() {
        let mut chat = Chat::new();
        chat.model = Some(Model {
            provider: Provider::Server,
            id: "m".into(),
            name: "m".into(),
            context_len: Some(32_768),
            efforts: vec![Effort::Off, Effort::High],
        });
        let turn = |chat: &mut Chat, name: &str, used: u32| {
            chat.ask(format!("{name}?")).unwrap();
            chat.receive(text(&name.repeat(2_000)));
            chat.receive(Ok(Event::Done {
                input_tokens: used - 100,
                output_tokens: 500,
                reasoning_tokens: Some(400),
                cut_off: false,
            }));
        };
        turn(&mut chat, "first", 1_500);
        turn(&mut chat, "second", 3_500);
        turn(&mut chat, "third", 5_000);
        assert_eq!(chat.used, 5_000);
        assert!(!chat.is_full(""));
        turn(&mut chat, "4", 27_000);
        assert!(chat.is_full(""));

        let (compact, cut) = chat.compact(false).unwrap();
        assert!(compact.handoff.is_some());
        // The last two fit in a fifth of the context.
        assert_eq!(cut, 2);
        assert!(compact.text.contains("second?") && !compact.text.contains("third?"));
        chat.compacted("the note", cut);
        assert!(!chat.is_full(""));
        assert_eq!(chat.compactions[0].note(), "the note");
        let sent = chat.messages(chat.turns.len());
        assert!(sent[0].content.ends_with("the note"));
        assert_eq!(sent[2].content, "third?");
        assert_eq!(sent.len(), 6);

        // The next one builds on it, and never covers a live turn.
        turn(&mut chat, &"fifth".repeat(4), 32_000);
        chat.ask("live".into()).unwrap();
        let (compact, cut) = chat.compact(false).unwrap();
        assert!(compact.handoff.is_none(), "it would not fit");
        assert_eq!(compact.earlier.as_deref(), Some("the note"));
        assert!(!compact.text.contains("second?") && !compact.text.contains("live"));
        assert_eq!(cut, 5);
        assert_eq!(chat.take_back().as_deref(), Some("live"));
    }

    #[test]
    fn levels_follow_the_model() {
        let model = |efforts: &[Effort]| {
            Some(Model {
                provider: Provider::Server,
                id: "m".into(),
                name: "M".into(),
                context_len: None,
                efforts: efforts.to_vec(),
            })
        };
        let gpt = model(&[Effort::Low, Effort::Medium, Effort::Max]);
        let mut chat = Chat::new();
        chat.model = gpt.clone();
        let cycle: Vec<_> = (0..5)
            .map(|_| {
                chat.cycle_effort();
                chat.effort().name()
            })
            .collect();
        // High, the default, runs as max here.
        assert_eq!(cycle, ["auto", "low", "medium", "max", "auto"]);
        let error = chat.set_effort("off").unwrap_err().to_string();
        assert!(error.ends_with("M has auto, low, medium, max"), "{error}");

        // The choice comes back with a model that has it.
        chat.set_effort("medium").unwrap();
        chat.model = model(&[Effort::Off, Effort::High]);
        assert_eq!(chat.effort(), Effort::High);
        chat.model = gpt;
        assert_eq!(chat.effort(), Effort::Medium);
    }

    #[test]
    fn ratings_survive_chatty_models() {
        for (reply, effort) in [
            ("low", Effort::Low),
            (" **Max**.", Effort::Max),
            ("High, because", Effort::High),
            ("", Effort::High),
            ("maximum", Effort::High),
        ] {
            assert_eq!(parse_rating(reply), effort, "{reply:?}");
        }
    }
}
