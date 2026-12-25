//! Guesses the user's next message, to offer it in the empty composer.

const SKIP: &str = "SKIP";
/// Longer guesses are not what people type.
const MAX_LEN: usize = 200;

pub fn prompt() -> String {
    format!(
        "<suggest-next-message>\n\
         This is not from the user. Predict the message they will send next, so it can be \
         offered in their empty message box.\n\
         - Write it exactly as they would type it: their language, tone and usual length, \
         judged from their own messages above.\n\
         - It follows up on your last reply: agree, redirect, answer what you asked, ask for \
         the next step or a related question, or report how it went.\n\
         - A plausible guess is enough; they can ignore it. Only if the conversation is clearly \
         over, reply exactly: {SKIP}\n\
         - One line, usually under 20 words. No quotes, no explanation.\n\
         </suggest-next-message>"
    )
}

/// The guess, if the model made one. Anything but a single short line is the
/// model explaining itself.
pub fn parse(reply: &str) -> Option<String> {
    let guess = reply.trim().trim_matches(['"', '“', '”']).trim();
    let usable = !guess.is_empty()
        && !guess.contains('\n')
        && guess.len() <= MAX_LEN
        && !guess.trim_end_matches('.').eq_ignore_ascii_case(SKIP);
    usable.then(|| guess.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_single_short_lines_count() {
        assert_eq!(parse(" yes, go ahead\n").as_deref(), Some("yes, go ahead"));
        assert_eq!(parse("\"run it\"").as_deref(), Some("run it"));
        for reply in [
            "",
            "SKIP",
            "Skip.",
            "They may:\n1. agree",
            &"a ".repeat(150),
        ] {
            assert_eq!(parse(reply), None, "{reply:?}");
        }
    }
}
