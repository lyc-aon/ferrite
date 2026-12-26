//! Names chats, for the tab and the list of earlier ones.

use crate::backend::{Backends, Effort, Item, Model, Prompt, Provider};
use serde_json::Value;

/// Names chats with OpenAI models; it is small and quick. Chats with a local
/// model are named by that model, so they stay on the user's machines.
const NAMING_MODEL: &str = "gpt-6-luna";
const NONE: &str = "NONE";
const KEEP: &str = "KEEP";
/// In characters.
const MAX_LEN: usize = 60;
/// Tern takes nothing longer for a code.
const MAX_CODE: usize = 8;
/// Lines of an icon's name and its character in hexadecimal.
const ICONS: &str = include_str!("icons.txt");

/// What a model makes of a chat. As a name that is `<icon> DOG: Barking at the
/// mailman`, which Tern shows with the icon as the tab's own.
#[derive(Debug, PartialEq)]
pub struct Label {
    icon: Option<char>,
    code: Option<String>,
    title: String,
}

/// The model to ask, for a chat with `current`.
pub fn model<'a>(current: &'a Model, models: &'a [Model]) -> &'a Model {
    let mut models = models.iter();
    let small = models.find(|m| m.provider == Provider::ChatGpt && m.id == NAMING_MODEL);
    match (current.provider, small) {
        (Provider::ChatGpt, Some(small)) => small,
        _ => current,
    }
}

/// The request for a label. `digest` is the chat in short, `name` what it is
/// called so far, and `own` whether the user chose that.
pub fn request(model: &Model, digest: &str, name: Option<&str>, own: bool) -> Option<Value> {
    // Models do not know the names of icons well, so they only say what one
    // could show.
    let now = match (name, name.and_then(code_and_title)) {
        (Some(name), _) if own => {
            format!("The user calls it \"{name}\", so label that, with exactly that as NAME.")
        }
        (_, Some(label)) => format!(
            "It has the label \"{label}\" now, and a good label stays. Reply with just {KEEP}, \
             unless each of the last three User lines is about something else than that label. A \
             single line off the subject is a side question: {KEEP}. Only when the user has left \
             the subject behind, reply with a label for what they talk about now."
        ),
        _ => format!(
            "If there is no subject yet, only greetings, small talk or trying things out, reply \
             with just: {NONE}"
        ),
    };
    let question = format!(
        "Label the conversation below for a narrow list, so that its user finds it again. Reply \
         with three lines and nothing else, like this:\n\n\
         ENGLISH ICON WORDS: dog, mailbox, letter, paw, bone\n\
         CODE: DOG\n\
         NAME: Barking at the mailman\n\n\
         ENGLISH ICON WORDS: five things an icon for it could show, best first, each an English \
         noun of one or two words, also when the conversation is in another language. Start with \
         the subject itself: the object it is about, or the language, tool or service by name if \
         it is about that, such as rust or docker. End with simpler, everyday things that still \
         stand for it. No bug, gear or chat bubble for the kind of work.\n\n\
         CODE: one word for the subject, 2 to 6 capital letters or digits. Shorten a longer word \
         so that it stays readable.\n\n\
         NAME: 2 to 5 words that say what it is about. It stands right after the code, so do not \
         repeat that. Be specific: no words that fit any conversation, such as chat, help or \
         question, and no activity such as fixing or explaining at the start. Write it in the \
         language of the lines marked User; if those are in English, in English. Only the first \
         word and names start with a capital.\n\n\
         {now}\n\n\
         <conversation>\n{digest}\n</conversation>"
    );
    let prompt = Prompt {
        model: &model.id,
        system: None,
        items: &[Item::User(&question)],
        tools: false,
        effort: Effort::Off.on(model),
        max_tokens: 100,
    };
    Backends::body(model.provider, &prompt).ok()
}

/// The label in the model's reply, if there is a new one.
pub fn parse(reply: &str) -> Option<Label> {
    // Some models write a label and then think better of it.
    let keeps = |line: &str| line.trim().trim_end_matches('.') == KEEP;
    if reply.lines().any(keeps) {
        return None;
    }
    let field = |name: &str| {
        let mut lines = reply.lines().filter_map(|line| line.split_once(':'));
        lines.find_map(|(key, value)| key.trim().ends_with(name).then_some(value.trim()))
    };
    let code = field("CODE").map(str::to_uppercase);
    let code = code.filter(|code| is_code(code));
    let mut title = clean(field("NAME")?.trim_matches('"').trim_end_matches('.'))?;
    // They repeat the code now and then, and the list has no room for that.
    if let (Some(code), Some((first, rest))) = (&code, title.split_once(' '))
        && first.eq_ignore_ascii_case(code)
    {
        let mut rest = rest.chars();
        title = rest
            .next()
            .into_iter()
            .flat_map(char::to_uppercase)
            .chain(rest)
            .collect();
    }
    Some(Label {
        icon: field("WORDS").and_then(|words| words.split(',').find_map(icon)),
        code,
        title,
    })
}

impl Label {
    /// The name this makes for a chat called `current` so far, if it is
    /// another. One that is the user's `own` only gets an icon.
    pub fn name(&self, current: Option<&str>, own: bool) -> Option<String> {
        let own = current.filter(|_| own);
        let title = own.unwrap_or(&self.title);
        let name = match (self.icon, &self.code) {
            // Tern wants both.
            (Some(icon), Some(code)) => format!("{icon} {code}: {title}"),
            (None, Some(code)) if own.is_none() => format!("{code}: {title}"),
            _ => title.to_owned(),
        };
        // The same label again may come with another icon, which is no reason
        // to change it.
        let label = current.and_then(code_and_title);
        let same = label.is_some() && label == code_and_title(&name);
        (!same && current != Some(name.as_str())).then_some(name)
    }
}

/// The icon called `word`.
fn icon(word: &str) -> Option<char> {
    let word = word.trim().to_lowercase().replace([' ', '-'], "_");
    let (_, rest) = ICONS.split_once(&format!("\n{word} "))?;
    char::from_u32(u32::from_str_radix(rest.lines().next()?, 16).ok()?)
}

/// `name` without its icon, if a model made it.
fn code_and_title(name: &str) -> Option<&str> {
    let label = match name.split_once(' ') {
        Some((icon, rest)) if !icon.is_ascii() && icon.chars().count() == 1 => rest,
        _ => name,
    };
    is_code(label.split_once(": ")?.0).then_some(label)
}

/// `name` for where its icon may not show: other terminals need a Nerd Font.
pub fn without_icon(name: &str) -> &str {
    code_and_title(name).unwrap_or(name)
}

fn is_code(code: &str) -> bool {
    let fits = |b: u8| b.is_ascii_uppercase() || b.is_ascii_digit();
    (1..=MAX_CODE).contains(&code.len()) && code.bytes().all(fits)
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

    const DOG: &str = "\u{f0a43} DOG: Barking at the mailman";

    #[test]
    fn labels_become_names() {
        let reply =
            "ENGLISH ICON WORDS: mailman, Dog, paw\nCODE: Dog\nNAME: Barking at the mailman.\n";
        let dog = parse(reply).unwrap();
        assert_eq!(dog.name(None, false).as_deref(), Some(DOG));
        let twice = parse(&reply.replace("NAME: B", "NAME: Dog b")).unwrap();
        assert_eq!(twice, dog);
        // The same with another icon.
        let paw = parse(&reply.replace("Dog, ", "")).unwrap();
        assert_ne!(paw.icon, dog.icon);
        assert_eq!(paw.name(Some(DOG), false), None);
        // From before there were icons, and the user's own.
        assert_eq!(dog.name(Some("Biscuit"), false).as_deref(), Some(DOG));
        assert_eq!(
            dog.name(Some("Dog school"), true).as_deref(),
            Some("\u{f0a43} DOG: Dog school")
        );
        // Without an icon there is.
        let plain = parse("WORDS: knee\nCODE: KNEE\nNAME: Pain when running").unwrap();
        assert_eq!(
            plain.name(None, false).as_deref(),
            Some("KNEE: Pain when running")
        );
        assert_eq!(plain.name(Some("My knee"), true), None);
        // Nor a code.
        let bare = parse("WORDS: dog\nCODE: far too long\nNAME: Biscuit").unwrap();
        assert_eq!(bare.name(None, false).as_deref(), Some("Biscuit"));
        for none in ["NONE", "KEEP", "", &format!("{reply}\nKEEP.")] {
            assert_eq!(parse(none), None, "{none:?}");
        }
    }

    #[test]
    fn icons_are_found_by_name() {
        assert_eq!(icon("Washing machine"), Some('\u{f072a}'));
        assert_eq!(icon("rust"), Some('\u{e7a8}'));
        for none in ["", "mailman", "dog f0a43", "#"] {
            assert_eq!(icon(none), None, "{none:?}");
        }
        let icons = ICONS.lines().filter(|line| !line.starts_with('#'));
        for line in icons {
            let (_, code) = line.split_once(' ').unwrap();
            let icon = u32::from_str_radix(code, 16).ok().and_then(char::from_u32);
            assert!(icon.is_some_and(|icon| !icon.is_ascii()), "{line}");
        }
    }

    #[test]
    fn names_are_safe_and_short() {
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
