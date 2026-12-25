//! The Anthropic Messages API, as local model servers speak it.

use crate::backend::{
    self, ApiError, Call, Effort, Event, Item, MODELS_TIMEOUT, Model, Prompt, Provider,
};
use crate::tools;
use anyhow::{Result, anyhow};
use reqwest::{RequestBuilder, Response};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub struct Client {
    http: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
}

impl Client {
    pub fn new(http: reqwest::Client, base_url: &str, api_key: Option<String>) -> Self {
        Self {
            http,
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
        }
    }

    pub async fn models(&self) -> Result<Vec<Model>> {
        #[derive(Deserialize)]
        struct List {
            data: Vec<Entry>,
        }
        #[derive(Deserialize)]
        struct Entry {
            id: String,
            /// SGLang and vLLM name the context length differently.
            #[serde(alias = "max_input_tokens")]
            max_model_len: Option<u32>,
        }
        let request = self.http.get(format!("{}/v1/models", self.base_url));
        let request = request.timeout(MODELS_TIMEOUT);
        let list: List = self.request(request).await?.json().await?;
        let models = list.data.into_iter().map(|entry| Model {
            provider: Provider::Server,
            name: entry.id.rsplit('/').next().unwrap_or(&entry.id).to_owned(),
            context_len: entry.max_model_len,
            efforts: efforts(&entry.id),
            id: entry.id,
        });
        Ok(models.collect())
    }

    pub async fn send(&self, body: &Value) -> Result<Response> {
        let request = self.http.post(format!("{}/v1/messages", self.base_url));
        self.request(request.json(body)).await
    }

    async fn request(&self, mut request: RequestBuilder) -> Result<Response> {
        request = request.header("anthropic-version", "2023-06-01");
        if let Some(key) = &self.api_key {
            request = request.header("x-api-key", key);
        }
        let response = request.send().await.map_err(|error| {
            // The full chain repeats the address and says little more.
            let reason = if error.is_timeout() {
                "it did not answer"
            } else if error.is_connect() {
                "nothing answers there"
            } else {
                "the connection broke"
            };
            anyhow!("cannot reach {}: {reason}", self.base_url)
        })?;
        backend::check(response, |_| None).await
    }
}

/// Servers do not list these. Qwen4 has three strengths besides off, and
/// servers map the others onto them.
fn efforts(id: &str) -> Vec<Effort> {
    if id.to_ascii_lowercase().contains("qwen4") {
        vec![Effort::Off, Effort::Low, Effort::High, Effort::Max]
    } else {
        Effort::ALL[1..].to_vec()
    }
}

pub fn body(prompt: &Prompt<'_>) -> Result<Value> {
    #[derive(Serialize)]
    struct Request<'a> {
        model: &'a str,
        max_tokens: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        system: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        thinking: Option<Thinking>,
        #[serde(skip_serializing_if = "Option::is_none")]
        output_config: Option<OutputConfig>,
        messages: Vec<Message<'a>>,
        tools: Vec<Tool>,
        tool_choice: ToolChoice,
        stream: bool,
    }
    #[derive(Serialize)]
    struct Tool {
        name: &'static str,
        description: &'static str,
        input_schema: Value,
    }
    #[derive(Serialize)]
    #[serde(tag = "type", rename_all = "lowercase")]
    enum ToolChoice {
        Auto,
        None,
    }
    #[derive(Serialize)]
    #[serde(tag = "type", rename_all = "lowercase")]
    enum Thinking {
        Disabled,
    }
    #[derive(Serialize)]
    struct OutputConfig {
        effort: &'static str,
    }
    let off = prompt.effort == Effort::Off;
    Ok(serde_json::to_value(Request {
        model: prompt.model,
        max_tokens: prompt.max_tokens,
        system: prompt.system,
        thinking: off.then_some(Thinking::Disabled),
        output_config: (!off).then_some(OutputConfig {
            effort: prompt.effort.name(),
        }),
        messages: messages(prompt.items),
        tools: tools::all()
            .into_iter()
            .map(|tool| Tool {
                name: tool.name,
                description: tool.description,
                input_schema: tool.parameters,
            })
            .collect(),
        tool_choice: if prompt.tools {
            ToolChoice::Auto
        } else {
            ToolChoice::None
        },
        stream: true,
    })?)
}

#[derive(Serialize)]
struct Message<'a> {
    role: &'static str,
    content: Vec<Block<'a>>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Block<'a> {
    Text {
        text: &'a str,
    },
    Thinking {
        thinking: &'a str,
        signature: &'static str,
    },
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: Value,
    },
    ToolResult {
        tool_use_id: &'a str,
        content: &'a str,
        is_error: bool,
    },
}

/// Roles must alternate, so what one side says in a row becomes one message.
fn messages<'a>(items: &[Item<'a>]) -> Vec<Message<'a>> {
    let mut messages: Vec<Message> = Vec::new();
    for item in items {
        let (role, block) = match *item {
            Item::User(text) => ("user", Block::Text { text }),
            Item::Assistant(text) => ("assistant", Block::Text { text }),
            Item::Thoughts { text: "", .. } => continue,
            Item::Thoughts { text, .. } => (
                "assistant",
                Block::Thinking {
                    thinking: text,
                    signature: "",
                },
            ),
            Item::Call(call) => (
                "assistant",
                Block::ToolUse {
                    id: &call.id,
                    name: &call.name,
                    // Only an object will do, whatever the model wrote.
                    input: serde_json::from_str(&call.arguments)
                        .ok()
                        .filter(Value::is_object)
                        .unwrap_or_else(|| Value::Object(Default::default())),
                },
            ),
            Item::Output(call) => (
                "user",
                Block::ToolResult {
                    tool_use_id: &call.id,
                    content: call.result(),
                    is_error: call.output.as_ref().is_some_and(|output| output.failed),
                },
            ),
        };
        match messages.last_mut() {
            Some(last) if last.role == role => last.content.push(block),
            _ => messages.push(Message {
                role,
                content: vec![block],
            }),
        }
    }
    messages
}

#[derive(Default)]
pub struct Decoder {
    /// The tool use being written.
    call: Option<Call>,
    input_tokens: u32,
    output_tokens: u32,
    cut_off: bool,
}

impl Decoder {
    /// `None` for events that say nothing about the reply.
    pub fn decode(&mut self, data: &[u8]) -> Result<Option<Event>> {
        #[derive(Deserialize)]
        #[serde(tag = "type", rename_all = "snake_case")]
        enum Wire {
            MessageStart {
                message: Start,
            },
            ContentBlockStart {
                content_block: Content,
            },
            ContentBlockDelta {
                delta: Delta,
            },
            ContentBlockStop,
            MessageDelta {
                delta: Stop,
                usage: Output,
            },
            MessageStop,
            /// Servers can fail after sending 200.
            Error {
                error: ApiError,
            },
            #[serde(other)]
            Other,
        }
        #[derive(Deserialize)]
        struct Start {
            usage: Input,
        }
        #[derive(Deserialize)]
        #[serde(tag = "type", rename_all = "snake_case")]
        enum Content {
            ToolUse {
                id: String,
                name: String,
            },
            #[serde(other)]
            Other,
        }
        #[derive(Deserialize)]
        struct Input {
            input_tokens: u32,
        }
        #[derive(Deserialize)]
        struct Output {
            output_tokens: u32,
        }
        #[derive(Deserialize)]
        struct Stop {
            stop_reason: Option<String>,
        }
        #[derive(Deserialize)]
        #[serde(tag = "type")]
        enum Delta {
            #[serde(rename = "text_delta")]
            Text { text: String },
            #[serde(rename = "thinking_delta")]
            Thinking { thinking: String },
            #[serde(rename = "input_json_delta")]
            Json { partial_json: String },
            #[serde(other)]
            Other,
        }
        match backend::parse(data)? {
            Wire::MessageStart { message } => self.input_tokens = message.usage.input_tokens,
            Wire::ContentBlockStart {
                content_block: Content::ToolUse { id, name },
            } => self.call = Some(Call::new(id, name, String::new())),
            Wire::ContentBlockStop => return Ok(self.call.take().map(Event::Call)),
            Wire::ContentBlockDelta { delta } => {
                return Ok(match delta {
                    Delta::Text { text } => Some(Event::Answer(text)),
                    Delta::Thinking { thinking } => Some(Event::Thinking(thinking)),
                    Delta::Json { partial_json } => {
                        if let Some(call) = &mut self.call {
                            call.arguments.push_str(&partial_json);
                        }
                        None
                    }
                    Delta::Other => None,
                });
            }
            Wire::MessageDelta { delta, usage } => {
                self.output_tokens = usage.output_tokens;
                self.cut_off = delta.stop_reason.as_deref() == Some("max_tokens");
            }
            Wire::MessageStop => {
                return Ok(Some(Event::Done {
                    input_tokens: self.input_tokens,
                    output_tokens: self.output_tokens,
                    reasoning_tokens: None,
                    cut_off: self.cut_off,
                }));
            }
            Wire::Error { error } => return Err(error.explain(|_| None, None)),
            Wire::ContentBlockStart { .. } | Wire::Other => {}
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{auth::Auth, backend::Backends, responses};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Serves one canned HTTP response, then collects events until done or error.
    async fn replay(status: &str, reply: &str) -> Result<Vec<Event>> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}/", listener.local_addr()?);
        let http = reqwest::Client::new();
        let auth = Auth::new(http.clone(), String::new(), "/nonexistent".into());
        let backends = Backends {
            server: Client::new(http.clone(), &url, None),
            chatgpt: responses::Client::new(http, String::new(), auth),
        };
        let body = body(&Prompt {
            model: "m",
            system: None,
            items: &[],
            tools: false,
            effort: Effort::Off,
            max_tokens: 1,
        })?;
        let sent = body.to_string();
        let response = format!("HTTP/1.1 {status}\r\nconnection: close\r\n\r\n{reply}");
        let server = async {
            let (mut socket, _) = listener.accept().await?;
            let mut request = Vec::new();
            while !request.ends_with(sent.as_bytes()) {
                socket.read_buf(&mut request).await?;
            }
            socket.write_all(response.as_bytes()).await?;
            socket.shutdown().await?;
            anyhow::Ok(())
        };
        let collect = async {
            let mut stream = backends.stream(Provider::Server, &body).await?;
            let mut events = Vec::new();
            loop {
                let event = stream.next().await?;
                let done = matches!(event, Event::Done { .. });
                events.push(event);
                if done {
                    return Ok(events);
                }
            }
        };
        let (served, events) = tokio::join!(server, collect);
        served?;
        events
    }

    const DELTA: &str = "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n";

    #[tokio::test]
    async fn unknown_events_do_not_break_a_reply() {
        let reply = format!(
            "data: {{\"type\":\"ping\"}}\n\n{DELTA}data: {{\"type\":\"message_stop\"}}\n\n"
        );
        let events = replay("200 OK", &reply).await.unwrap();
        assert_eq!(events[0], Event::Answer("hi".into()));
        assert_eq!(events.len(), 2);
    }

    #[tokio::test]
    async fn tool_use_goes_both_ways() {
        let reply = [
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"c1","name":"read","input":{}}}"#,
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}"#,
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"a\"}"}}"#,
            r#"{"type":"content_block_stop","index":1}"#,
            r#"{"type":"message_stop"}"#,
        ]
        .map(|event| format!("data: {event}\n\n"))
        .concat();
        let events = replay("200 OK", &reply).await.unwrap();
        let mut call = Call::new("c1".into(), "read".into(), r#"{"path":"a"}"#.into());
        assert_eq!(events[0], Event::Call(call.clone()));

        call.output = Some(crate::backend::Output {
            text: "17".into(),
            summary: String::new(),
            failed: false,
            took: Default::default(),
        });
        let thoughts = Item::Thoughts {
            text: "hm",
            sealed: &[],
        };
        let sent = messages(&[
            Item::User("add"),
            thoughts,
            Item::Call(&call),
            Item::Output(&call),
            Item::User("and?"),
        ]);
        assert_eq!(
            serde_json::to_value(sent).unwrap(),
            serde_json::json!([
                {"role": "user", "content": [{"type": "text", "text": "add"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hm", "signature": ""},
                    {"type": "tool_use", "id": "c1", "name": "read", "input": {"path": "a"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": "17", "is_error": false},
                    {"type": "text", "text": "and?"}]}
            ])
        );
    }

    #[tokio::test]
    async fn failures_are_reported() {
        let error = r#"{"type":"error","error":{"type":"x","message":"too long"}}"#;
        let http = replay("400 Bad Request", error).await.unwrap_err();
        assert_eq!(http.to_string(), "400 Bad Request: too long");

        let reply = format!("event: error\ndata: {error}\n\n");
        let in_stream = replay("200 OK", &reply).await.unwrap_err();
        assert_eq!(in_stream.to_string(), "too long");

        let cut_off = replay("200 OK", DELTA).await.unwrap_err();
        assert!(cut_off.to_string().contains("mid-reply"));
    }
}
