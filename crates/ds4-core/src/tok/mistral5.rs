//! Mistral 5 (NemoChonk) Tekken tokenizer support.
//!
//! Maps the special tokens from `gguf-tools/mistral5_convert.py`
//! (`tokenizer.ggml.pre = "tekken"`, `tekken_special_count`) and the
//! `bpe_tokenize_text_qwen35` pre-tokenizer (`020454c459 ds4.c:46952-47077`,
//! `47197-47261`).  Mistral 5 uses tiktoken-style whole-piece BPE: merges are
//! looked up directly in the vocabulary (`bpe_rank`, ds4.c:46487-46502) and
//! only ids at or above the special-token count are candidates.

use super::{bpe_emit_piece, GgufFile, TokError, Vocab};
use regex::Regex;
use std::sync::OnceLock;

const DEFAULT_SPECIAL_COUNT: u32 = 1000;

pub(super) fn specials(v: &mut Vocab, g: &GgufFile) -> Result<(), TokError> {
    if g.get_string("tokenizer.ggml.pre") != Some(b"tekken") {
        return Err(TokError::InvalidTokenizer("Mistral 5 Tekken pretokenizer"));
    }
    v.bos_id = g
        .get_token_id("tokenizer.ggml.bos_token_id")
        .unwrap_or_else(|| v.lookup_opt("<s>"));
    v.eos_id = g
        .get_token_id("tokenizer.ggml.eos_token_id")
        .unwrap_or_else(|| v.lookup_opt("</s>"));
    v.inst_start_id = v.lookup_opt("[INST]");
    v.inst_end_id = v.lookup_opt("[/INST]");
    v.system_id = v.lookup_opt("[SYSTEM_PROMPT]");
    v.system_end_id = v.lookup_opt("[/SYSTEM_PROMPT]");
    v.settings_start_id = v.lookup_opt("[MODEL_SETTINGS]");
    v.settings_end_id = v.lookup_opt("[/MODEL_SETTINGS]");
    v.user_id = v.inst_start_id;
    v.assistant_id = v.inst_end_id;
    v.observation_id = -1;
    v.sop_id = -1;
    v.think_start_id = v.lookup_opt("[THINK]");
    v.think_end_id = v.lookup_opt("[/THINK]");
    v.tool_call_start_id = v.lookup_opt("[TOOL_CALLS]");
    v.tool_call_end_id = -1;
    v.tool_response_start_id = v.lookup_opt("[TOOL_RESULTS]");
    v.tool_response_end_id = v.lookup_opt("[/TOOL_RESULTS]");
    v.arg_key_start_id = -1;
    v.arg_key_end_id = -1;
    v.arg_value_start_id = -1;
    v.arg_value_end_id = -1;
    v.dsml_id = -1;
    Ok(())
}

/// Read the special-token split point. `bpe_min_id` is the first non-special
/// vocabulary id; ids below it are never produced by a merge (`ds4.c:47231-47235`).
pub(super) fn special_count(g: &GgufFile) -> u32 {
    g.get_u32("tokenizer.ggml.tekken_special_count")
        .unwrap_or(DEFAULT_SPECIAL_COUNT)
}

/// Tekken v15 pre-tokenizer classes (devteapot/ds4 commit 8df90c0,
/// gguf-tools/gen_tekken_unicode.py): U = Lu Lt Lm Lo M, W = Ll Lm Lo M.
struct Classes {
    letter: Regex,
    mark: Regex,
    number: Regex,
    space: Regex,
    upper: Regex,
    lower: Regex,
}

fn classes() -> &'static Classes {
    static CLASSES: OnceLock<Classes> = OnceLock::new();
    CLASSES.get_or_init(|| Classes {
        letter: Regex::new(r"\A\p{L}\z").unwrap(),
        mark: Regex::new(r"\A\p{M}\z").unwrap(),
        number: Regex::new(r"\A\p{N}\z").unwrap(),
        space: Regex::new(r"\A\s\z").unwrap(),
        upper: Regex::new(r"\A[\p{Lu}\p{Lt}]\z").unwrap(),
        lower: Regex::new(r"\A\p{Ll}\z").unwrap(),
    })
}

fn class(re: fn(&Classes) -> &Regex, c: char) -> bool {
    if c.is_ascii() {
        return false;
    }
    let mut buf = [0u8; 4];
    re(classes()).is_match(c.encode_utf8(&mut buf))
}

fn is_letter(c: char) -> bool {
    c.is_ascii_alphabetic() || class(|x| &x.letter, c)
}

fn is_mark(c: char) -> bool {
    class(|x| &x.mark, c)
}

fn is_number(c: char) -> bool {
    c.is_ascii_digit() || class(|x| &x.number, c)
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c') || class(|x| &x.space, c)
}

fn is_upper(c: char) -> bool {
    c.is_ascii_uppercase() || class(|x| &x.upper, c)
}

fn is_lower(c: char) -> bool {
    c.is_ascii_lowercase() || class(|x| &x.lower, c)
}

fn char_at(text: &str, pos: usize) -> Option<(char, usize)> {
    text[pos..].chars().next().map(|c| (c, c.len_utf8()))
}

fn match_word(text: &str, start: usize, lower_form: bool) -> Option<usize> {
    let len = text.len();
    let mut p = start;
    let mut shared_end = 0usize;
    while p < len {
        let (c, n) = char_at(text, p)?;
        if !(is_letter(c) || is_mark(c)) || is_lower(c) {
            break;
        }
        p += n;
        if is_mark(c) || !is_upper(c) {
            shared_end = p;
        }
    }
    if !lower_form {
        return if p > start { Some(p) } else { None };
    }
    let upper_end = p;
    while p < len {
        let (c, n) = char_at(text, p)?;
        if !(is_letter(c) || is_mark(c)) || (!is_mark(c) && is_upper(c)) {
            break;
        }
        p += n;
    }
    if p > upper_end {
        Some(p)
    } else if shared_end > 0 {
        Some(shared_end)
    } else {
        None
    }
}

/// Tekken v15 split pattern (devteapot/ds4 ds4.c:47088-47190):
/// `[^\r\n\p{L}\p{N}]?U*W+ | [^\r\n\p{L}\p{N}]?U+W* |
///  \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2} |
///   ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+`.
/// Rust's regex crate has no lookaround, so the numbered groups are counted
/// from the right and the remainder mirrors the C scanner directly.
fn piece(text: &str) -> usize {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let Some((first, first_len)) = char_at(text, 0) else {
        return 0;
    };

    if is_number(first) {
        let mut p = 0usize;
        let mut n = 0usize;
        while let Some((c, w)) = char_at(text, p) {
            if !is_number(c) {
                break;
            }
            p += w;
            n += 1;
        }
        let take = if n % 3 == 0 { 3 } else { n % 3 };
        let mut pos = 0usize;
        for _ in 0..take {
            if let Some((_, w)) = char_at(text, pos) {
                pos += w;
            }
        }
        return pos;
    }

    if first != '\r' && first != '\n' {
        let mut end = 0usize;
        for lower_form in [true, false] {
            if !is_letter(first) {
                if let Some(e) = match_word(text, first_len, lower_form) {
                    end = e;
                    break;
                }
            }
            if (is_letter(first) || is_mark(first)) && end == 0 {
                if let Some(e) = match_word(text, 0, lower_form) {
                    end = e;
                    break;
                }
            }
        }
        if end > 0 {
            return end;
        }
    }

    let mut p = if first == ' ' { first_len } else { 0 };
    let first_p = p;
    while p < len {
        let Some((c, w)) = char_at(text, p) else {
            break;
        };
        if is_space(c) || is_letter(c) || is_number(c) {
            break;
        }
        p += w;
    }
    if p > first_p {
        while p < len && matches!(bytes[p], b'\r' | b'\n' | b'/') {
            p += 1;
        }
        return p;
    }

    if is_space(first) {
        let mut p = 0usize;
        let mut last_newline_end = 0usize;
        let mut last_ws_start = 0usize;
        let mut nspace = 0usize;
        while let Some((c, w)) = char_at(text, p) {
            if !is_space(c) {
                break;
            }
            last_ws_start = p;
            if c == '\r' || c == '\n' {
                last_newline_end = p + w;
            }
            p += w;
            nspace += 1;
        }
        return if last_newline_end > 0 {
            last_newline_end
        } else if nspace > 1 && p < len {
            last_ws_start
        } else {
            p
        };
    }

    first_len
}

pub(super) fn encode(v: &Vocab, text: &[u8], out: &mut Vec<i32>) {
    let Ok(text) = std::str::from_utf8(text) else {
        super::bpe_tokenize_text_dots3(v, text, out);
        return;
    };
    let mut rest = text;
    while !rest.is_empty() {
        let end = piece(rest);
        if end == 0 {
            break;
        }
        bpe_emit_piece(v, rest[..end].as_bytes(), out);
        rest = &rest[end..];
    }
}

#[cfg(test)]
mod tests {
    use super::piece;

    #[test]
    fn tekken_splits_digit_groups_from_the_right() {
        let mut rest = "1234567";
        let mut pieces = Vec::new();
        while !rest.is_empty() {
            let end = piece(rest);
            pieces.push(&rest[..end]);
            rest = &rest[end..];
        }
        assert_eq!(pieces, vec!["1", "234", "567"]);
        assert_eq!(piece("100"), 3);
    }

    #[test]
    fn tekken_splits_words_and_punctuation() {
        assert_eq!(piece("helloWorld"), 5);
        assert_eq!(piece("World"), 5);
        assert_eq!(piece(",\n/"), 3);
        assert_eq!(piece(" !!"), 3);
    }
}
