//! The OpenAI Responses API, on the user's ChatGPT plan.
//! <https://developers.openai.com/siwc/token-sharing-open-source>

use crate::auth::Auth;
use crate::backend::{
    self, ApiError, Call, Effort, Event, Item, MODELS_TIMEOUT, Model, Prompt, Provider,
};
use crate::tools;
use anyhow::{Context, Result, anyhow, bail};
use reqwest::Response;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Where users see and limit what ferrite uses of their plan.
pub const USAGE_URL: &str = "https://chatgpt.com/settings/usage";

pub struct Client {
    http: reqwest::Client,
    base_url: String,
    pub auth: Auth,
}

impl Client {
    pub fn new(http: reqwest::Client, base_url: String, auth: Auth) -> Self {
        Self {
            http,
            base_url,
            auth,
        }
    }

    /// The account's models; none when signed out.
    pub async fn models(&self) -> Result<Vec<Model>> {
        #[derive(Deserialize)]
        struct List {
            models: Vec<Entry>,
        }
        #[derive(Deserialize)]
        struct Entry {
            slug: String,
            display_name: String,
            visibility: Option<String>,
            context_window: Option<u32>,
            #[serde(default)]
            supported_reasoning_levels: Vec<Level>,
        }
        #[derive(Deserialize)]
        struct Level {
            effort: String,
        }
        if self.auth.email()?.is_none() {
            return Ok(Vec::new());
        }
        let token = self.auth.token().await?;
        let request = self.http.get(format!("{}/models", self.base_url));
        let request = request.timeout(MODELS_TIMEOUT);
        let response = request.bearer_auth(token).send().await;
        let response = backend::check(response.context("cannot reach OpenAI")?, explain).await?;
        let list: List = response.json().await?;
        let listed = list
            .models
            .into_iter()
            .filter(|entry| entry.visibility.as_deref() == Some("list"));
        let models = listed.map(|entry| {
            let mut efforts: Vec<_> = entry
                .supported_reasoning_levels
                .iter()
                .filter_map(|level| match level.effort.as_str() {
                    "none" => Some(Effort::Off),
                    name => Effort::parse(name),
                })
                .collect();
            if efforts.is_empty() {
                // What every current model takes.
                efforts = vec![Effort::Low, Effort::Medium, Effort::High];
            }
            efforts.sort_by_key(|&effort| effort as u8);
            Model {
                provider: Provider::ChatGpt,
                id: entry.slug,
                name: entry.display_name,
                context_len: entry.context_window,
                efforts,
            }
        });
        Ok(models.collect())
    }

    pub async fn send(&self, body: &Value) -> Result<Response> {
        let token = self.auth.token().await?;
        let request = self.http.post(format!("{}/responses", self.base_url));
        let response = request.bearer_auth(token).json(body).send().await;
        backend::check(response.context("cannot reach OpenAI")?, explain).await
    }
}

/// What to do about errors whose own message does not say.
fn explain(code: &str) -> Option<&'static str> {
    Some(match code {
        "subscription_sharing_usage_limit_exceeded" => {
            "ChatGPT usage limit reached. It may be your plan's, or the one set for \
             ferrite: https://chatgpt.com/settings/usage"
        }
        "subscription_sharing_user_not_eligible" => {
            "this ChatGPT account or workspace does not allow using its plan in other apps"
        }
        "subscription_sharing_usage_unavailable" | "subscription_sharing_user_unavailable" => {
            "OpenAI could not check your ChatGPT plan just now; try again in a moment"
        }
        "subscription_sharing_invalid_user" => "OpenAI rejected the sign-in; run /login again",
        _ => return None,
    })
}

/// The plan route takes no reply limit, so `max_tokens` is left out.
pub fn body(prompt: &Prompt<'_>) -> Result<Value> {
    #[derive(Serialize)]
    struct Request<'a> {
        model: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        instructions: Option<&'a str>,
        input: Vec<Value>,
        include: [&'static str; 1],
        tools: Vec<Value>,
        tool_choice: &'static str,
        reasoning: Reasoning,
        store: bool,
        stream: bool,
    }
    #[derive(Serialize)]
    struct Reasoning {
        effort: &'static str,
        summary: &'static str,
    }
    Ok(serde_json::to_value(Request {
        model: prompt.model,
        instructions: prompt.system,
        input: input(prompt.items),
        // Lets the model pick up its reasoning after using a tool.
        include: ["reasoning.encrypted_content"],
        tools: tools::all()
            .into_iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                    "strict": false,
                })
            })
            .collect(),
        tool_choice: if prompt.tools { "auto" } else { "none" },
        reasoning: Reasoning {
            effort: match prompt.effort {
                Effort::Off => "none",
                effort => effort.name(),
            },
            summary: "auto",
        },
        store: false,
        stream: true,
    })?)
}

fn input(items: &[Item<'_>]) -> Vec<Value> {
    let mut input = Vec::with_capacity(items.len());
    for item in items {
        input.push(match *item {
            Item::User(text) => json!({"role": "user", "content": text}),
            Item::Assistant(text) => json!({"role": "assistant", "content": text}),
            Item::Thoughts { sealed, .. } => {
                input.extend_from_slice(sealed);
                continue;
            }
            Item::Call(call) => json!({
                "type": "function_call",
                "call_id": call.id,
                "name": call.name,
                "arguments": call.arguments,
            }),
            Item::Output(call) => json!({
                "type": "function_call_output",
                "call_id": call.id,
                "output": call.result(),
            }),
        });
    }
    input
}

#[derive(Default)]
pub struct Decoder {
    /// A summary part has been shown, so the next one starts a paragraph.
    summarized: bool,
}

impl Decoder {
    /// `None` for events that say nothing about the reply.
    pub fn decode(&mut self, data: &[u8]) -> Result<Option<Event>> {
        #[derive(Deserialize)]
        #[serde(tag = "type")]
        enum Wire {
            #[serde(rename = "response.output_item.added")]
            Item { item: Item },
            #[serde(rename = "response.output_item.done")]
            ItemDone { item: Value },
            #[serde(rename = "response.reasoning_summary_part.added")]
            SummaryPart,
            #[serde(rename = "response.reasoning_summary_text.delta")]
            Summary { delta: String },
            #[serde(
                rename = "response.output_text.delta",
                alias = "response.refusal.delta"
            )]
            Text { delta: String },
            #[serde(rename = "response.completed")]
            Completed { response: Outcome },
            #[serde(rename = "response.incomplete")]
            Incomplete { response: Outcome },
            #[serde(rename = "response.failed")]
            Failed { response: Outcome },
            #[serde(rename = "error")]
            Error {
                error: Option<ApiError>,
                message: Option<String>,
            },
            #[serde(other)]
            Other,
        }
        #[derive(Deserialize)]
        struct Item {
            r#type: String,
        }
        #[derive(Deserialize)]
        struct Outcome {
            usage: Option<Usage>,
            error: Option<ApiError>,
            incomplete_details: Option<Incomplete>,
        }
        #[derive(Deserialize)]
        struct Usage {
            input_tokens: u32,
            output_tokens: u32,
            output_tokens_details: Option<Details>,
        }
        #[derive(Deserialize)]
        struct Details {
            reasoning_tokens: u32,
        }
        #[derive(Deserialize)]
        struct Incomplete {
            reason: String,
        }
        fn done(usage: Option<Usage>, cut_off: bool) -> Result<Option<Event>> {
            let usage = usage.unwrap_or(Usage {
                input_tokens: 0,
                output_tokens: 0,
                output_tokens_details: None,
            });
            Ok(Some(Event::Done {
                input_tokens: usage.input_tokens,
                output_tokens: usage.output_tokens,
                reasoning_tokens: usage
                    .output_tokens_details
                    .map(|details| details.reasoning_tokens),
                cut_off,
            }))
        }
        fn fail(error: Option<ApiError>) -> Result<Option<Event>> {
            Err(match error {
                Some(error) => error.explain(explain, None),
                None => anyhow!("OpenAI could not finish the reply"),
            })
        }
        match backend::parse(data)? {
            // The first summary can take ten seconds more, and may never come.
            Wire::Item { item } if item.r#type == "reasoning" => {
                Ok(Some(Event::Thinking(String::new())))
            }
            Wire::ItemDone { item } => Ok(match item["type"].as_str() {
                Some("reasoning") => Some(Event::Sealed(item)),
                Some("function_call") => {
                    let field = |name: &str| item[name].as_str().unwrap_or_default().to_owned();
                    Some(Event::Call(Call::new(
                        field("call_id"),
                        field("name"),
                        field("arguments"),
                    )))
                }
                _ => None,
            }),
            Wire::SummaryPart if self.summarized => Ok(Some(Event::Thinking("\n\n".into()))),
            Wire::Summary { delta } => {
                self.summarized = true;
                Ok(Some(Event::Thinking(delta)))
            }
            Wire::Text { delta } => Ok(Some(Event::Answer(delta))),
            Wire::Completed { response } => done(response.usage, false),
            Wire::Incomplete { response } => match response.incomplete_details {
                Some(details) if details.reason != "max_output_tokens" => {
                    bail!("OpenAI ended the reply early: {}", details.reason)
                }
                _ => done(response.usage, true),
            },
            Wire::Failed { response } => fail(response.error),
            Wire::Error { error, message } => match message {
                Some(message) => bail!("{message}"),
                None => fail(error),
            },
            Wire::Item { .. } | Wire::SummaryPart | Wire::Other => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(events: &[&str]) -> Result<Vec<Event>> {
        let mut decoder = Decoder::default();
        let decoded = events.iter().map(|event| decoder.decode(event.as_bytes()));
        decoded.filter_map(Result::transpose).collect()
    }

    #[test]
    fn reads_a_reply_with_two_summary_parts() {
        let events = decode(&[
            r#"{"type":"response.created","response":{}}"#,
            r#"{"type":"response.output_item.added","item":{"type":"reasoning","summary":[]}}"#,
            r#"{"type":"response.reasoning_summary_part.added","part":{}}"#,
            r#"{"type":"response.reasoning_summary_text.delta","delta":"a"}"#,
            r#"{"type":"response.reasoning_summary_part.added","part":{}}"#,
            r#"{"type":"response.reasoning_summary_text.delta","delta":"b"}"#,
            r#"{"type":"response.output_item.done","item":{"type":"reasoning","encrypted_content":"x"}}"#,
            r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"c","name":"read","arguments":"{}"}}"#,
            r#"{"type":"response.output_item.added","item":{"type":"message"}}"#,
            r#"{"type":"response.output_text.delta","delta":"hi","item_id":"x"}"#,
            r#"{"type":"response.completed","response":{"error":null,"incomplete_details":null,"usage":{"input_tokens":7,"output_tokens":9,"output_tokens_details":{"reasoning_tokens":4},"total_tokens":16}}}"#,
        ]);
        let thinking = |text: &str| Event::Thinking(text.into());
        assert_eq!(
            events.unwrap(),
            [
                thinking(""),
                thinking("a"),
                thinking("\n\n"),
                thinking("b"),
                Event::Sealed(json!({"type": "reasoning", "encrypted_content": "x"})),
                Event::Call(Call::new("c".into(), "read".into(), "{}".into())),
                Event::Answer("hi".into()),
                Event::Done {
                    input_tokens: 7,
                    output_tokens: 9,
                    reasoning_tokens: Some(4),
                    cut_off: false
                },
            ]
        );
    }

    #[test]
    fn failures_say_what_to_do() {
        let limit = decode(&[
            r#"{"type":"response.failed","response":{"error":{"code":"subscription_sharing_usage_limit_exceeded","message":"x"}}}"#,
        ]);
        assert!(limit.unwrap_err().to_string().contains(USAGE_URL));
        let other = decode(&[
            r#"{"type":"response.failed","response":{"error":{"code":"server_error","message":"boom"}}}"#,
        ]);
        assert_eq!(other.unwrap_err().to_string(), "boom");
        let flat = decode(&[r#"{"type":"error","code":"x","message":"flat"}"#]);
        assert_eq!(flat.unwrap_err().to_string(), "flat");
        let filtered = decode(&[
            r#"{"type":"response.incomplete","response":{"incomplete_details":{"reason":"content_filter"}}}"#,
        ]);
        assert!(filtered.is_err());
    }
}
