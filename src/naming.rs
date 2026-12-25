//! Names chats, for the tab and the list of earlier ones.

use crate::backend::{Backends, Effort, Item, Model, Prompt, Provider};
use serde_json::Value;

/// Names chats with OpenAI models; it is small and quick. Chats with a local
/// model are named by that model, so they stay on the user's machines.
const NAMING_MODEL: &str = "gpt-6-luna";
const NONE: &str = "NONE";
/// In characters.
const MAX_LEN: usize = 60;

/// The model to ask, for a chat with `current`.
pub fn model<'a>(current: &'a Model, models: &'a [Model]) -> &'a Model {
    let mut models = models.iter();
    let small = models.find(|m| m.provider == Provider::ChatGpt && m.id == NAMING_MODEL);
    match (current.provider, small) {
        (Provider::ChatGpt, Some(small)) => small,
        _ => current,
    }
}

/// The request for a name. `digest` is the chat in short, `name` what it is
/// called so far.
pub fn request(model: &Model, digest: &str, name: Option<&str>) -> Option<Value> {
    let keep = name.map_or(String::new(), |name| {
        format!(
            "- It is called \"{name}\" now. Compare that with the last messages: if they are still \
             about it, or about a detail, a next step or a side question, reply with exactly that \
             name. If the last few are all about something else, name that instead.\n"
        )
    });
    let question = format!(
        "Name the conversation below for a narrow list that cuts names off after about 15 \
         characters, so that its user finds it again.\n\n\
         - 2 to 5 words, the most telling one first: start with the subject, not with an activity \
         such as fixing, teaching or explaining.\n\
         - Be specific. Leave out words that fit any conversation, such as chat, help or \
         question.\n\
         - Write it in the language of the lines marked User; if those are in English, in \
         English. Only the first word and names start with a capital.\n\
         - If there is no subject yet, only greetings, small talk or trying things out, reply \
         exactly: {NONE}\n\
         {keep}\
         - Reply with the name only: no quotes, no full stop, no explanation.\n\n\
         <conversation>\n{digest}\n</conversation>"
    );
    let prompt = Prompt {
        model: &model.id,
        system: None,
        items: &[Item::User(&question)],
        tools: false,
        effort: Effort::Off.on(model),
        max_tokens: 32,
    };
    Backends::body(model.provider, &prompt).ok()
}

/// The name in the model's reply, if there is one.
pub fn parse(reply: &str) -> Option<String> {
    let reply = reply.trim();
    if reply.contains('\n') || reply.trim_end_matches('.').eq_ignore_ascii_case(NONE) {
        return None;
    }
    clean(reply.trim_matches(['"', '“', '”']).trim_end_matches('.'))
}

/// Makes a name fit for a tab: one short line without control characters,
/// which terminals would act on.
pub fn clean(name: &str) -> Option<String> {
    let line = name.trim().lines().next()?;
    let visible = line.chars().filter(|c| !c.is_control()).take(MAX_LEN);
    let name = visible.collect::<String>().trim().to_owned();
    (!name.is_empty()).then_some(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_safe_and_short() {
        assert_eq!(
            parse("\"Rust build time.\"\n").as_deref(),
            Some("Rust build time")
        );
        for reply in ["NONE", "none.", "", "The user:\nsaid hi"] {
            assert_eq!(parse(reply), None, "{reply:?}");
        }
        assert_eq!(clean(" a\x1b]0;b\x07\tc \nd").as_deref(), Some("a]0;bc"));
        assert_eq!(clean(&"é".repeat(100)).unwrap().chars().count(), MAX_LEN);
        assert_eq!(clean(" \n"), None);
    }

    #[test]
    fn local_chats_are_named_locally() {
        let model = |provider, id: &str| Model {
            provider,
            id: id.into(),
            name: id.into(),
            context_len: None,
            efforts: vec![Effort::Off],
        };
        let local = model(Provider::Server, "qwen");
        let big = model(Provider::ChatGpt, "astra");
        let all = [
            local.clone(),
            big.clone(),
            model(Provider::ChatGpt, NAMING_MODEL),
        ];
        assert_eq!(super::model(&big, &all).id, NAMING_MODEL);
        assert_eq!(super::model(&local, &all).id, "qwen");
        assert_eq!(super::model(&big, &all[..2]).id, "astra");
    }
}
