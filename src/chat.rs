//! The conversation: what was said, and what gets sent to the model.

use crate::backend::{
    Backends, Call, Effort, Event, Item, Model, Output, Prompt, Provider, Stream,
};
use crate::compact::{self, Compact};
use crate::tools::Report;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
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
/// Follows the note when it covers the start of a task still going on.
const REQUEST_INTRO: &str = "Go on with this request; the note says how far you got:\n\n";

/// How many exchanges a digest has from the beginning and the end.
const DIGEST_FIRST: usize = 2;
const DIGEST_LAST: usize = 6;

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
    /// Replaces ferrite's own system prompt.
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
#[derive(Serialize, Deserialize)]
pub struct Compaction {
    /// How many turns there were when it was made.
    at: usize,
    /// What the model sees: the intro and the note.
    message: String,
    /// It replaces the turns before this one.
    until: usize,
    /// The request being worked on, if the note cuts into its turns.
    request: Option<String>,
    pub before: u32,
    pub after: u32,
}

impl Compaction {
    pub fn note(&self) -> &str {
        self.message
            .strip_prefix(NOTE_INTRO)
            .unwrap_or(&self.message)
    }
}

/// How much of a chat has been dealt with.
#[derive(Clone, Copy, Default)]
pub struct Seen {
    pub turns: usize,
    pub compactions: usize,
}

/// Something that happened in a chat, with its index among its kind.
pub enum Step<'a> {
    Turn(usize, &'a Turn),
    Compaction(usize, &'a Compaction),
}

/// What a turn replies to.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Input {
    Prompt(String),
    /// The output of the calls in the turn before.
    Results,
}

/// One reply of the model, and what led to it.
#[derive(Serialize, Deserialize)]
pub struct Turn {
    pub input: Input,
    pub thoughts: String,
    /// The same in a form only the service can read.
    sealed: Vec<Value>,
    pub answer: String,
    pub calls: Vec<Call>,
    /// The model that wrote it.
    pub model: (Provider, String),
    pub phase: Phase,
    /// How long the model reasoned, once it has stopped.
    pub thought_for: Option<Duration>,
    /// Output speed in tokens per second, once complete.
    pub speed: Option<f32>,
    /// The effort picked for this turn, if it was automatic.
    pub picked: Option<Effort>,
    #[serde(skip, default = "Instant::now")]
    phase_began: Instant,
    #[serde(skip, default = "Instant::now")]
    began: Instant,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Waiting,
    Thinking,
    Answering,
    /// The reply is complete, its tool calls are running.
    Calling,
    Done,
    /// The reply hit a length limit.
    CutOff,
    Stopped,
    Failed(String),
}

impl Phase {
    pub fn is_live(&self) -> bool {
        matches!(
            self,
            Self::Waiting | Self::Thinking | Self::Answering | Self::Calling
        )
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
    pub fn ask(&mut self, input: Input) -> Result<Ask> {
        let model = self.model.clone().context("no model chosen; use /model")?;
        // Tool output is counted already.
        let max_tokens = self.reply_budget(&model, &input);
        let system = self.system();
        // A task goes on with the effort picked for its prompt.
        let picked = match input {
            Input::Results => self.turns.last().and_then(|turn| turn.picked),
            Input::Prompt(_) => None,
        };
        let now = Instant::now();
        self.turns.push(Turn {
            input,
            thoughts: String::new(),
            sealed: Vec::new(),
            answer: String::new(),
            calls: Vec::new(),
            model: (model.provider, model.id.clone()),
            phase: Phase::Waiting,
            thought_for: None,
            speed: None,
            picked,
            phase_began: now,
            began: now,
        });
        let mut items = self.items(self.turns.len());
        let request = Backends::body(
            model.provider,
            &Prompt {
                model: &model.id,
                system: Some(&system),
                items: &items,
                tools: true,
                // For auto, the rating replaces this.
                effort: match (self.wanted, picked) {
                    (Effort::Auto, Some(picked)) => picked,
                    (wanted, _) => wanted,
                }
                .on(&model),
                max_tokens,
            },
        )?;
        let mut rating = None;
        if self.wanted == Effort::Auto
            && picked.is_none()
            && let Some(Input::Prompt(prompt)) = self.turns.last().map(|turn| &turn.input)
        {
            // The rest of the conversation stays as it is, so the server can
            // reuse what it has cached of it.
            let prompt = rating_prompt(prompt);
            items.pop();
            items.push(Item::User(&prompt));
            let effort = Effort::Off.on(&model);
            let body = Prompt {
                model: &model.id,
                system: Some(&system),
                items: &items,
                tools: false,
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

    /// A request that asks something about the chat without becoming part of
    /// it, once a reply is done.
    pub fn aside(&self, question: &str) -> Option<(Provider, Value)> {
        let model = self.model.as_ref()?;
        let last = self.turns.last()?;
        if last.phase != Phase::Done {
            return None;
        }
        let mut items = self.items(self.turns.len());
        items.push(Item::User(question));
        let prompt = Prompt {
            model: &model.id,
            system: Some(&self.system()),
            items: &items,
            tools: false,
            effort: Effort::Off.on(model),
            max_tokens: 64,
        };
        let body = Backends::body(model.provider, &prompt).ok()?;
        Some((model.provider, body))
    }

    /// The chat in short, to name it by: how it began and what it came to,
    /// without the work in between.
    pub fn digest(&self) -> String {
        let starts = (0..self.turns.len()).filter(|&at| self.turns[at].prompt().is_some());
        let starts: Vec<_> = starts.collect();
        let cut = |text: &str, len| text.trim().chars().take(len).collect::<String>();
        let mut digest = String::new();
        for (index, &start) in starts.iter().enumerate() {
            if index >= DIGEST_FIRST && index + DIGEST_LAST < starts.len() {
                if index == DIGEST_FIRST {
                    digest += "[…]\n\n";
                }
                continue;
            }
            let end = starts.get(index + 1).map_or(self.turns.len(), |&next| next);
            let prompt = self.turns[start].prompt().unwrap_or_default();
            let answer = &self.turns[end - 1].answer;
            digest += &format!(
                "User: {}\nAssistant: {}\n\n",
                cut(prompt, 400),
                cut(answer, 200)
            );
        }
        digest
    }

    fn system(&self) -> String {
        self.system.clone().unwrap_or_else(crate::system_prompt)
    }

    /// Takes up a saved chat.
    pub fn restore(&mut self, turns: Vec<Turn>, compactions: Vec<Compaction>, used: u32) {
        self.turns = turns;
        self.compactions = compactions;
        self.used = used;
    }

    /// The next thing that happened after what `seen` covers, leaving out the
    /// live turn.
    pub fn next_step(&self, seen: &mut Seen) -> Option<Step<'_>> {
        if let Some(next) = self.compactions.get(seen.compactions)
            && next.at <= seen.turns
        {
            seen.compactions += 1;
            return Some(Step::Compaction(seen.compactions - 1, next));
        }
        let turn = self.turns.get(seen.turns)?;
        if turn.phase.is_live() {
            return None;
        }
        seen.turns += 1;
        Some(Step::Turn(seen.turns - 1, turn))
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
            Ok(Event::Sealed(item)) => turn.sealed.push(item),
            Ok(Event::Call(call)) => turn.calls.push(call),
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
                turn.speed = Some(output_tokens as f32 / turn.began.elapsed().as_secs_f32());
                if cut_off {
                    // The last call may be incomplete.
                    turn.calls.clear();
                    turn.enter(Phase::CutOff);
                } else if turn.calls.is_empty() {
                    turn.enter(Phase::Done);
                } else {
                    turn.enter(Phase::Calling);
                }
                // Reasoning is only sent back while the task goes on. Where the
                // service does not count it, its share of the text has to do.
                let reasoning = if turn.phase == Phase::Calling {
                    0
                } else {
                    reasoning_tokens.unwrap_or_else(|| {
                        let thoughts = turn.thoughts.len() as f32;
                        let share = thoughts / (thoughts + turn.answer.len() as f32).max(1.0);
                        (output_tokens as f32 * share) as u32
                    })
                };
                self.used = input_tokens + output_tokens.saturating_sub(reasoning);
            }
            Err(error) => turn.enter(Phase::Failed(format!("{error:#}"))),
        }
    }

    /// The calls the live turn waits for.
    pub fn pending_calls(&self) -> Option<&[Call]> {
        let turn = self.turns.last()?;
        (turn.phase == Phase::Calling).then_some(&turn.calls)
    }

    /// Takes news of one of the live turn's calls. The turn is complete once
    /// all of them are.
    pub fn called(&mut self, index: usize, report: Report) {
        let Some(turn) = self.turns.last_mut() else {
            return;
        };
        match report {
            Report::Live(text) => turn.calls[index].live = text,
            Report::Done(output) => {
                self.used += estimate(output.text.len());
                turn.calls[index].output = Some(output);
                if turn.calls.iter().all(|call| call.output.is_some()) {
                    turn.enter(Phase::Done);
                }
            }
        }
    }

    /// Ends the live turn early, keeping what arrived.
    pub fn stop(&mut self) {
        let Some(turn) = self.turns.last_mut() else {
            return;
        };
        let counted = turn.phase == Phase::Calling;
        // The model must get an answer to each of its calls.
        for call in turn.calls.iter_mut().filter(|call| call.output.is_none()) {
            let text = format!("{}\n[the user stopped this]", call.live.trim_end());
            if counted {
                self.used += estimate(text.len());
            }
            call.output = Some(Output {
                text: text.trim_start().to_owned(),
                summary: "stopped".into(),
                failed: true,
                took: Duration::ZERO,
            });
        }
        turn.enter(Phase::Stopped);
        if !counted {
            self.used += estimate(turn.size());
        }
    }

    /// Removes the live turn and returns what it was to reply to.
    pub fn take_back(&mut self) -> Option<Input> {
        let turn = self.turns.pop_if(|turn| turn.phase.is_live())?;
        Some(turn.input)
    }

    /// The first turn the model still sees as it is.
    fn first_turn(&self) -> usize {
        self.compactions.last().map_or(0, |last| last.until)
    }

    /// What the model sees of the turns before `end`: the note on the older
    /// ones, then the others. Turns that failed or produced nothing are left
    /// out.
    fn items(&self, end: usize) -> Vec<Item<'_>> {
        let first = self.first_turn();
        let turns = &self.turns[first..end];
        let mut items = Vec::with_capacity(turns.len() * 2 + 3);
        if let Some(last) = self.compactions.last() {
            items.extend([Item::User(&last.message), Item::Assistant(NOTE_REPLY)]);
            items.extend(last.request.as_deref().map(Item::User));
        }
        // Earlier reasoning only matters within the task at hand.
        let task = turns.iter().rposition(|turn| turn.input != Input::Results);
        let model = self.model.as_ref();
        let wrote = |turn: &Turn| {
            model.is_some_and(|model| turn.model.0 == model.provider && turn.model.1 == model.id)
        };
        for (index, turn) in turns.iter().enumerate() {
            let usable = turn.is_usable();
            if (usable || turn.phase.is_live())
                && let Input::Prompt(prompt) = &turn.input
            {
                items.push(Item::User(prompt));
            }
            if !usable {
                continue;
            }
            // Other models cannot read it, and finished turns do without.
            if task.is_none_or(|task| index >= task) && !turn.calls.is_empty() && wrote(turn) {
                items.push(Item::Thoughts {
                    text: &turn.thoughts,
                    sealed: &turn.sealed,
                });
            }
            if !turn.answer.is_empty() {
                items.push(Item::Assistant(&turn.answer));
            }
            items.extend(turn.calls.iter().map(Item::Call));
            items.extend(turn.calls.iter().map(Item::Output));
        }
        items
    }

    /// The size at which the chat gets compacted on its own.
    pub fn compact_at(&self) -> Option<u32> {
        let len = self.model.as_ref()?.context_len?;
        Some(len / 5 * 4)
    }

    /// Whether the chat should be compacted before it goes on with `input`.
    pub fn is_full(&self, input: &Input) -> bool {
        // A note and the turns kept beside it take less than a third, so
        // below that a long prompt is what fills it.
        self.compact_at().is_some_and(|limit| {
            self.used + estimate(input.size()) > limit && self.used > limit * 5 / 12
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
            let turn = &self.turns[cut - 1];
            // The model has yet to see what its last calls returned.
            let unseen = cut == end && !turn.calls.is_empty();
            if estimate(kept + turn.size()) > keep && !unseen {
                break;
            }
            kept += turn.size();
            cut -= 1;
        }

        let earlier = self.compactions.last().map(|last| last.note().to_owned());
        let mut text = String::new();
        for turn in self.turns[start..cut].iter().filter(|t| t.is_usable()) {
            turn.write_to(&mut text);
        }
        ensure!(
            text.len() >= MIN_COMPACT,
            "the chat is too short to compact yet"
        );

        let room = compact::note_tokens(&model);
        // The chat has been this long before, so asking at its end will fit.
        let fits = model
            .context_len
            .is_none_or(|len| self.used - self.used.min(estimate(kept)) + room + 1024 <= len);
        let mut handoff = None;
        let system = self.system();
        if fits && !too_long {
            let prompt = compact::handoff_prompt(&model);
            let mut items = self.items(cut);
            items.push(Item::User(&prompt));
            let prompt = Prompt {
                model: &model.id,
                system: Some(&system),
                items: &items,
                tools: false,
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
            let items = chat.items(chat.turns.len());
            items.iter().map(|item| item_size(item)).sum()
        };
        let (before, old_size) = (self.used, size(self));
        let goes_on = self.turns.get(until).map(|turn| &turn.input) == Some(&Input::Results);
        let prompt = self.turns[..until].iter().rev().find_map(Turn::prompt);
        let request = prompt.filter(|_| goes_on);
        let request = request.map(|prompt| format!("{REQUEST_INTRO}{prompt}"));
        self.compactions.push(Compaction {
            at: self.turns.len(),
            request,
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
    fn reply_budget(&self, model: &Model, input: &Input) -> u32 {
        let Some(len) = model.context_len else {
            return MAX_REPLY_TOKENS;
        };
        let input = self.used + estimate(input.size()) + 256;
        len.saturating_sub(input)
            .clamp(MIN_REPLY_TOKENS, MAX_REPLY_TOKENS)
    }
}

/// The bytes an item adds to the conversation.
fn item_size(item: &Item<'_>) -> usize {
    match item {
        Item::User(text) | Item::Assistant(text) => text.len(),
        Item::Thoughts { text, .. } => text.len(),
        Item::Call(call) => call.arguments.len(),
        Item::Output(call) => call.result().len(),
    }
}

impl Input {
    /// What it adds to the conversation, in bytes. Tool output counts with the
    /// turn that asked for it.
    fn size(&self) -> usize {
        match self {
            Self::Prompt(prompt) => prompt.len(),
            Self::Results => 0,
        }
    }
}

impl Turn {
    pub fn prompt(&self) -> Option<&str> {
        match &self.input {
            Input::Prompt(prompt) => Some(prompt),
            Input::Results => None,
        }
    }

    /// Whether it can be sent back to the model.
    fn is_usable(&self) -> bool {
        let empty = self.answer.is_empty() && self.calls.is_empty();
        !empty && !matches!(self.phase, Phase::Failed(_))
    }

    /// What it adds to the conversation, in bytes.
    fn size(&self) -> usize {
        if !self.is_usable() {
            return 0;
        }
        let calls = self.calls.iter();
        let calls = calls.map(|call| call.arguments.len() + call.result().len());
        self.input.size() + self.answer.len() + calls.sum::<usize>()
    }

    /// Writes it out for a summary.
    fn write_to(&self, text: &mut String) {
        if let Some(prompt) = self.prompt() {
            *text += &format!("User:\n{prompt}\n\n");
        }
        if !self.answer.is_empty() {
            *text += &format!("Assistant:\n{}\n\n", self.answer);
        }
        for call in &self.calls {
            let (name, arguments, result) = (&call.name, &call.arguments, call.result());
            *text += &format!("Assistant used {name} {arguments}, which returned:\n{result}\n\n");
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
pub mod tests {
    use super::*;

    fn text(text: &str) -> Result<Event> {
        Ok(Event::Answer(text.into()))
    }

    fn prompt(text: &str) -> Input {
        Input::Prompt(text.into())
    }

    /// What the model sees, with a mark for whose it is.
    fn sent(chat: &Chat) -> Vec<String> {
        let items = chat.items(chat.turns.len());
        let sent = items.iter().map(|item| match item {
            Item::User(text) => format!("> {text}"),
            Item::Assistant(text) => format!("< {text}"),
            Item::Thoughts { text, .. } => format!("({text})"),
            Item::Call(call) => format!("call {}", call.id),
            Item::Output(call) => format!("{}: {}", call.id, call.result()),
        });
        sent.collect()
    }

    impl Chat {
        /// Everything about it that matters, to compare.
        pub fn overview(&self) -> (Vec<String>, u32, usize) {
            (sent(self), self.used, self.turns.len())
        }
    }

    /// A chat with tool use, a compaction and a turn after it.
    pub fn chat_with_note() -> Chat {
        let mut chat = Chat::new();
        chat.model = Some(Model {
            provider: Provider::Server,
            id: "m".into(),
            name: "m".into(),
            context_len: Some(32_768),
            efforts: vec![Effort::Off, Effort::High],
        });
        let done = || {
            Ok(Event::Done {
                input_tokens: 500,
                output_tokens: 50,
                reasoning_tokens: Some(20),
                cut_off: false,
            })
        };
        chat.ask(prompt("first")).unwrap();
        chat.receive(Ok(Event::Thinking("hm".into())));
        let call = Call::new("a".into(), "read".into(), "{}".into());
        chat.receive(Ok(Event::Call(call)));
        chat.receive(done());
        let output = Output {
            text: "A".into(),
            summary: "1 line".into(),
            failed: false,
            took: Duration::from_millis(3),
        };
        chat.called(0, Report::Done(output));
        chat.ask(Input::Results).unwrap();
        chat.receive(text("one"));
        chat.receive(done());
        chat.compacted("the note", 1);
        chat.ask(prompt("second")).unwrap();
        chat.receive(text("two"));
        chat.receive(done());
        chat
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

        chat.ask(prompt("fails")).unwrap();
        chat.receive(text("partial"));
        chat.receive(Err(anyhow::anyhow!("connection lost")));

        chat.ask(prompt("stopped before answering")).unwrap();
        chat.stop();

        chat.ask(prompt("stopped midway")).unwrap();
        chat.receive(text("one two"));
        chat.stop();

        chat.ask(prompt("now")).unwrap();
        assert_eq!(sent(&chat), ["> stopped midway", "< one two", "> now"]);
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
            chat.ask(prompt(&format!("{name}?"))).unwrap();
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
        assert!(!chat.is_full(&Input::Results));
        turn(&mut chat, "4", 27_000);
        assert!(chat.is_full(&Input::Results));

        let (compact, cut) = chat.compact(false).unwrap();
        assert!(compact.handoff.is_some());
        // The last two fit in a fifth of the context.
        assert_eq!(cut, 2);
        assert!(compact.text.contains("second?") && !compact.text.contains("third?"));
        chat.compacted("the note", cut);
        assert!(!chat.is_full(&Input::Results));
        assert_eq!(chat.compactions[0].note(), "the note");
        let items = sent(&chat);
        assert!(items[0].ends_with("the note"));
        assert_eq!(items[2], "> third?");
        assert_eq!(items.len(), 6);

        // The next one builds on it, and never covers a live turn.
        turn(&mut chat, &"fifth".repeat(4), 32_000);
        chat.ask(prompt("live")).unwrap();
        let (compact, cut) = chat.compact(false).unwrap();
        assert!(compact.handoff.is_none(), "it would not fit");
        assert_eq!(compact.earlier.as_deref(), Some("the note"));
        assert!(!compact.text.contains("second?") && !compact.text.contains("live"));
        assert_eq!(cut, 5);
        assert_eq!(chat.take_back(), Some(prompt("live")));
    }

    #[test]
    fn a_task_goes_on_through_tools_and_compaction() {
        let mut chat = Chat::new();
        chat.model = Some(Model {
            provider: Provider::Server,
            id: "m".into(),
            name: "m".into(),
            context_len: Some(32_768),
            efforts: vec![Effort::Off, Effort::High],
        });
        let done = |used| {
            Ok(Event::Done {
                input_tokens: used,
                output_tokens: 0,
                reasoning_tokens: None,
                cut_off: false,
            })
        };
        let read = |chat: &mut Chat, id: &str, used, result: &str| {
            chat.receive(Ok(Event::Thinking(format!("why {id}"))));
            chat.receive(Ok(Event::Call(Call::new(
                id.into(),
                "read".into(),
                "{}".into(),
            ))));
            assert!(chat.pending_calls().is_none(), "the reply is not complete");
            chat.receive(done(used));
            assert_eq!(chat.pending_calls().unwrap().len(), 1);
            let output = Output {
                text: result.into(),
                summary: String::new(),
                failed: false,
                took: Duration::ZERO,
            };
            chat.called(0, Report::Done(output));
            assert!(!chat.is_live());
        };
        chat.ask(prompt("task")).unwrap();
        read(&mut chat, "a", 100, "A");
        chat.ask(Input::Results).unwrap();
        // Reasoning goes back while the task lasts, and only then.
        assert_eq!(sent(&chat), ["> task", "(why a)", "call a", "a: A"]);
        chat.receive(text("half"));
        read(&mut chat, "b", 20_000, &"B".repeat(21_000));
        assert_eq!(chat.used, 27_000);
        assert!(chat.is_full(&Input::Results));

        // What was just read stays, and so does the request.
        chat.turns[0].calls[0].output.as_mut().unwrap().text = "A".repeat(9_000);
        let (compact, cut) = chat.compact(false).unwrap();
        assert_eq!(cut, 1);
        assert!(compact.handoff.is_some());
        assert!(compact.text.contains("task") && compact.text.contains("AAA"));
        chat.compacted("the note", cut);
        chat.ask(Input::Results).unwrap();
        let items = sent(&chat);
        assert!(items[0].ends_with("the note"));
        assert!(items[2].starts_with("> ") && items[2].ends_with("\n\ntask"));
        assert_eq!(items[3..6], ["(why b)", "< half", "call b"]);
        assert_eq!(items.len(), 7);

        chat.receive(text("answer"));
        chat.receive(done(9_000));
        chat.ask(prompt("next")).unwrap();
        assert!(!sent(&chat).contains(&"(why b)".to_owned()));

        // Every call gets an answer, even if stopped.
        chat.receive(Ok(Event::Call(Call::new(
            "c".into(),
            "read".into(),
            "{}".into(),
        ))));
        chat.receive(done(9_000));
        chat.called(0, Report::Live("so far".into()));
        chat.stop();
        chat.ask(prompt("again")).unwrap();
        let items = sent(&chat);
        assert_eq!(items[items.len() - 2], "c: so far\n[the user stopped this]");
    }

    #[test]
    fn digests_skip_the_middle() {
        let mut chat = chat_with_note();
        assert_eq!(
            chat.digest(),
            "User: first\nAssistant: one\n\nUser: second\nAssistant: two\n\n"
        );
        for number in 3..=10 {
            chat.ask(prompt(&format!("p{number} {}", "x".repeat(500))))
                .unwrap();
            chat.receive(text("a"));
            chat.stop();
        }
        let digest = chat.digest();
        assert!(digest.contains("second") && digest.contains("[…]\n\nUser: p5"));
        assert!(!digest.contains("p3") && !digest.contains("p4") && digest.contains("p10"));
        assert!(digest.len() < 4_000);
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
