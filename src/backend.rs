//! What the chat needs from a model, whichever service runs it.

use crate::{anthropic, responses, sse};
use anyhow::{Context, Result, anyhow, bail};
use reqwest::{Response, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::Duration;

/// Keeps a hanging service from holding up the list of models.
pub const MODELS_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    /// The server at `--url`.
    Server,
    /// OpenAI, on the user's ChatGPT plan.
    ChatGpt,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub provider: Provider,
    pub id: String,
    pub name: String,
    pub context_len: Option<u32>,
    /// The strengths it really has, weakest first. Never empty.
    pub efforts: Vec<Effort>,
}

/// How much the model reasons before it answers.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    /// The model rates each message and picks low, high or max.
    Auto,
    Off,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl Effort {
    pub const ALL: [Self; 7] = [
        Self::Auto,
        Self::Off,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Xhigh,
        Self::Max,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|effort| effort.name() == name)
    }

    /// The strength `model` runs for this one: itself, else the next stronger
    /// one it has, else its strongest.
    pub fn on(self, model: &Model) -> Self {
        let stronger = model.efforts.iter().find(|&&effort| effort >= self);
        *stronger.or(model.efforts.last()).unwrap_or(&self)
    }
}

/// One entry of what the model sees.
#[derive(Clone, Copy)]
pub enum Item<'a> {
    User(&'a str),
    /// Reasoning from earlier in the same task.
    Thoughts {
        text: &'a str,
        sealed: &'a [Value],
    },
    Assistant(&'a str),
    /// The model used a tool.
    Call(&'a Call),
    /// What came of it.
    Output(&'a Call),
}

/// The model's use of a tool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Call {
    pub id: String,
    pub name: String,
    /// JSON, as the model wrote it.
    pub arguments: String,
    /// The end of its output while it runs.
    #[serde(skip)]
    pub live: String,
    /// Once it has run.
    pub output: Option<Output>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Output {
    /// What the model gets to see.
    pub text: String,
    /// A few words for the user.
    pub summary: String,
    pub failed: bool,
    pub took: Duration,
}

impl Call {
    pub fn new(id: String, name: String, arguments: String) -> Self {
        Self {
            id,
            name,
            arguments,
            live: String::new(),
            output: None,
        }
    }

    pub fn result(&self) -> &str {
        self.output.as_ref().map_or("", |output| &output.text)
    }
}

/// One request, before it takes a service's format.
pub struct Prompt<'a> {
    pub model: &'a str,
    pub system: Option<&'a str>,
    pub items: &'a [Item<'a>],
    /// Whether the model may use tools. It is told about them regardless, as
    /// services want to know the tools a conversation used.
    pub tools: bool,
    /// One the model has.
    pub effort: Effort,
    /// A limit for the reply, where the service takes one.
    pub max_tokens: u32,
}

#[derive(Debug, PartialEq)]
pub enum Event {
    /// More reasoning. Empty when a service only says that it has begun.
    Thinking(String),
    /// Reasoning only the service can read, to be sent back to it.
    Sealed(Value),
    Answer(String),
    Call(Call),
    /// The reply is complete.
    Done {
        input_tokens: u32,
        output_tokens: u32,
        /// How much of the output was reasoning, if the service says.
        reasoning_tokens: Option<u32>,
        /// It ended at a length limit.
        cut_off: bool,
    },
}

/// The services models can come from.
pub struct Backends {
    pub server: anthropic::Client,
    pub chatgpt: responses::Client,
}

#[derive(Default)]
pub struct Catalog {
    pub models: Vec<Model>,
    /// Why some models may be missing.
    pub problems: Vec<String>,
}

/// What ferrite remembers between runs.
#[derive(Default, Serialize, Deserialize)]
pub struct Settings {
    pub model: Option<(Provider, String)>,
    /// Whether to suggest the next message; yes if never set.
    pub suggest: Option<bool>,
}

impl Settings {
    pub fn suggests(&self) -> bool {
        self.suggest.unwrap_or(true)
    }
}

impl Catalog {
    /// The model to start with: the one asked for, else the last one used,
    /// else the first.
    pub fn choose(&self, wanted: Option<&str>, last: &Settings) -> Result<Model> {
        let models = &self.models;
        let model = match (wanted, &last.model) {
            (Some(id), _) => {
                // Some servers answer requests for unknown models anyway.
                let model = models.iter().find(|model| model.id == id);
                Some(model.with_context(|| self.explain(&format!("no model called {id}")))?)
            }
            (None, Some((provider, id))) => models
                .iter()
                .find(|model| model.provider == *provider && model.id == *id),
            (None, None) => None,
        };
        let model = model.or(models.first());
        model
            .cloned()
            .with_context(|| self.explain("no models found"))
    }

    fn explain(&self, error: &str) -> String {
        let mut text = error.to_owned();
        for problem in &self.problems {
            text.push_str("; ");
            text.push_str(problem);
        }
        text
    }
}

impl Backends {
    /// Every model on offer.
    pub async fn catalog(&self) -> Catalog {
        let (server, chatgpt) = tokio::join!(self.server.models(), self.chatgpt.models());
        let mut catalog = Catalog::default();
        for (name, result) in [("model server", server), ("ChatGPT", chatgpt)] {
            match result {
                Ok(models) => catalog.models.extend(models),
                Err(error) => catalog.problems.push(format!("{name}: {error:#}")),
            }
        }
        catalog
    }

    /// Serializes a prompt, so it can outlive the conversation it borrows.
    pub fn body(provider: Provider, prompt: &Prompt<'_>) -> Result<Value> {
        match provider {
            Provider::Server => anthropic::body(prompt),
            Provider::ChatGpt => responses::body(prompt),
        }
    }

    /// Changes the effort in a body.
    pub fn set_effort(provider: Provider, body: &mut Value, effort: Effort) {
        let options = match provider {
            Provider::Server => "output_config",
            Provider::ChatGpt => "reasoning",
        };
        body[options]["effort"] = effort.name().into();
    }

    pub async fn stream(&self, provider: Provider, body: &Value) -> Result<Stream> {
        let (response, decoder) = match provider {
            Provider::Server => (
                self.server.send(body).await?,
                Decoder::Anthropic(anthropic::Decoder::default()),
            ),
            Provider::ChatGpt => (
                self.chatgpt.send(body).await?,
                Decoder::Responses(responses::Decoder::default()),
            ),
        };
        Ok(Stream {
            response,
            parser: sse::Parser::default(),
            decoder,
        })
    }
}

enum Decoder {
    Anthropic(anthropic::Decoder),
    Responses(responses::Decoder),
}

/// One streaming reply. Dropping it closes the connection, which makes the
/// server stop generating.
pub struct Stream {
    response: Response,
    parser: sse::Parser,
    decoder: Decoder,
}

impl Stream {
    /// The whole answer, and whether it was cut off.
    pub async fn text(&mut self) -> Result<(String, bool)> {
        let mut answer = String::new();
        loop {
            match self.next().await? {
                Event::Answer(text) => answer.push_str(&text),
                Event::Thinking(_) | Event::Sealed(_) | Event::Call(_) => {}
                Event::Done { cut_off, .. } => return Ok((answer, cut_off)),
            }
        }
    }

    /// Next event. The reply is complete only once `Done` arrives; a
    /// connection that closes before then is an error.
    pub async fn next(&mut self) -> Result<Event> {
        loop {
            while let Some(data) = self.parser.next() {
                let event = match &mut self.decoder {
                    Decoder::Anthropic(decoder) => decoder.decode(&data),
                    Decoder::Responses(decoder) => decoder.decode(&data),
                }?;
                if let Some(event) = event {
                    return Ok(event);
                }
            }
            match self.response.chunk().await.context("reply interrupted")? {
                Some(chunk) => self.parser.push(&chunk),
                None => bail!("server closed the connection mid-reply"),
            }
        }
    }
}

/// The request does not fit the model's context.
#[derive(Debug)]
pub struct TooLong(String);

impl std::fmt::Display for TooLong {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TooLong {}

/// Parses one event's JSON.
pub fn parse<'a, T: Deserialize<'a>>(data: &'a [u8]) -> Result<T> {
    serde_json::from_slice(data)
        .with_context(|| format!("unexpected event: {}", String::from_utf8_lossy(data)))
}

/// Passes on a successful response; turns any other into an error with the
/// service's own explanation, using `explain` for codes it knows.
pub async fn check(
    response: Response,
    explain: fn(&str) -> Option<&'static str>,
) -> Result<Response> {
    #[derive(Deserialize)]
    struct Body {
        error: Option<ApiError>,
        detail: Option<String>,
    }
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let text = response.text().await?;
    let Ok(body) = serde_json::from_str::<Body>(&text) else {
        bail!("{status}: {text}");
    };
    if let Some(error) = body.error {
        return Err(error.explain(explain, Some(status)));
    }
    bail!("{status}: {}", body.detail.unwrap_or(text));
}

#[derive(Debug, Deserialize)]
pub struct ApiError {
    pub message: String,
    /// A string where present; some servers send the HTTP status as a number.
    code: Option<Value>,
}

impl ApiError {
    /// Turns it into an error for the user, using `explain` for codes it knows.
    pub fn explain(
        self,
        explain: fn(&str) -> Option<&'static str>,
        status: Option<StatusCode>,
    ) -> anyhow::Error {
        let code = self.code.as_ref().and_then(Value::as_str);
        // Servers without codes only say so in words.
        let too_long = ["maximum context length", "prompt is too long"];
        if code == Some("context_length_exceeded")
            || too_long.iter().any(|words| self.message.contains(words))
        {
            return TooLong(self.message).into();
        }
        match (code.and_then(explain), status) {
            (Some(explanation), _) => anyhow!(explanation),
            (None, Some(status)) => anyhow!("{status}: {}", self.message),
            (None, None) => anyhow!(self.message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_efforts_run_as_the_next_stronger_one() {
        use Effort::*;
        let model = |efforts: &[Effort]| Model {
            provider: Provider::Server,
            id: String::new(),
            name: String::new(),
            context_len: None,
            efforts: efforts.to_vec(),
        };
        let qwen = model(&[Off, Low, High, Max]);
        assert_eq!([Off, Medium, Xhigh].map(|e| e.on(&qwen)), [Off, High, Max]);
        let gpt = model(&[Low, Medium, High, Xhigh]);
        assert_eq!([Off, Medium, Max].map(|e| e.on(&gpt)), [Low, Medium, Xhigh]);
    }
}
