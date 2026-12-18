//! Mistral 5 chat carriage ported from pr-1421 `0454c459` `ds4_server.c`.
//!
//! Prompt renderer: `render_mistral5_chat_prompt_text` (ds4_server.c:3782-3835).
//! Generated-message parser: `parse_mistral5_generated_message_ex`
//! (ds4_server.c:6843-6863). Alias suffix rules: `mistral5_alias_suffix`,
//! `model_alias_disables_thinking`, `model_alias_enables_thinking`
//! (ds4_server.c:1186-1235). Thinking-visible text: Mistral 5 branch of
//! `build_thinking_visible_text` (ds4_server.c:13067-13082).

use crate::ChatThinkMode;

pub const BOS: &str = "<s>";
pub const TURN_END: &str = "</s>";
pub const SYSTEM_PROMPT_OPEN: &str = "[SYSTEM_PROMPT]";
pub const SYSTEM_PROMPT_CLOSE: &str = "[/SYSTEM_PROMPT]";
pub const MODEL_SETTINGS_OPEN: &str = "[MODEL_SETTINGS]";
pub const MODEL_SETTINGS_CLOSE: &str = "[/MODEL_SETTINGS]";
pub const INST_OPEN: &str = "[INST]";
pub const INST_CLOSE: &str = "[/INST]";
pub const TOOL_RESULTS_OPEN: &str = "[TOOL_RESULTS]";
pub const TOOL_RESULTS_CLOSE: &str = "[/TOOL_RESULTS]";
pub const THINK_OPEN: &str = "[THINK]";
pub const THINK_CLOSE: &str = "[/THINK]";

const SYSTEM_SEPARATOR: &str = "\n\n";

/// Model ids the alias parser recognizes (ds4_server.c:1188-1190).
pub const MODEL_IDS: [&str; 3] = ["mistral-5-nano", "mistral-5-flash", "mistral-5-mini"];
const ALIAS_PREFIXES: [&str; 2] = ["mistralai/", "mistral/"];
const THINK_DISABLE_SUFFIXES: [&str; 3] = ["-chat", "-no-think", "-nothink"];
const THINK_ENABLE_SUFFIX: &str = "-reasoner";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

impl Role {
    /// Map a wire role name; `None` for roles this carriage does not emit.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "system" => Some(Self::System),
            "developer" => Some(Self::Developer),
            "user" => Some(Self::User),
            "assistant" => Some(Self::Assistant),
            "tool" => Some(Self::Tool),
            _ => None,
        }
    }

    fn is_instruction(self) -> bool {
        matches!(self, Self::System | Self::Developer)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
    pub reasoning: String,
}

/// Render one Mistral 5 chat prompt (ds4_server.c:3782-3835).
///
/// `tool_schemas` is the pre-rendered schema text, as in the C signature; an
/// empty string behaves like `None` (`tool_schemas[0]` check, line 3799).
pub fn render_prompt(
    messages: &[Message],
    tool_schemas: Option<&str>,
    think: ChatThinkMode,
) -> String {
    let mut out = String::from(BOS);
    let mut has_system = false;

    // System/developer messages aggregate into one leading block regardless of
    // position in the history (ds4_server.c:3788-3798).
    for message in messages.iter().filter(|m| m.role.is_instruction()) {
        if has_system {
            out.push_str(SYSTEM_SEPARATOR);
        } else {
            out.push_str(SYSTEM_PROMPT_OPEN);
            has_system = true;
        }
        out.push_str(&message.content);
    }

    // Tool schemas join the system block, opening one if absent
    // (ds4_server.c:3799-3808).
    let schema = tool_schemas.unwrap_or("");
    if !schema.is_empty() {
        if has_system {
            out.push_str(SYSTEM_SEPARATOR);
        } else {
            out.push_str(SYSTEM_PROMPT_OPEN);
            has_system = true;
        }
        out.push_str(schema);
    }
    if has_system {
        out.push_str(SYSTEM_PROMPT_CLOSE);
    }

    // mistral-common v15 renders the reasoning effort after the system block
    // and before the first [INST] (devteapot/ds4 ds4.c:47507-47520).
    let effort = match think {
        ChatThinkMode::None => None,
        ChatThinkMode::Low => Some("low"),
        ChatThinkMode::High => Some("high"),
        ChatThinkMode::Max => Some("max"),
    };
    if let Some(effort) = effort {
        out.push_str(MODEL_SETTINGS_OPEN);
        out.push_str("{\"reasoning_effort\": \"");
        out.push_str(effort);
        out.push_str("\"}");
        out.push_str(MODEL_SETTINGS_CLOSE);
    }

    for message in messages.iter().filter(|m| !m.role.is_instruction()) {
        match message.role {
            Role::User => {
                out.push_str(INST_OPEN);
                out.push_str(&message.content);
                out.push_str(INST_CLOSE);
            }
            Role::Tool => {
                out.push_str(TOOL_RESULTS_OPEN);
                out.push_str(&message.content);
                out.push_str(TOOL_RESULTS_CLOSE);
            }
            Role::Assistant => {
                if !message.reasoning.is_empty() {
                    out.push_str(THINK_OPEN);
                    out.push_str(&message.reasoning);
                    out.push_str(THINK_CLOSE);
                }
                out.push_str(&message.content);
                out.push_str(TURN_END);
            }
            Role::System | Role::Developer => {}
        }
    }

    if think != ChatThinkMode::None {
        out.push_str(THINK_OPEN);
    }
    out
}

/// C `require_thinking_closed` for the generated-message parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingClose {
    Optional,
    Required,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedMessage {
    pub content: String,
    /// `None` where the C parser leaves `reasoning_out` NULL; a present empty
    /// string is preserved.
    pub reasoning: Option<String>,
}

/// Split a generated Mistral 5 message into reasoning and content
/// (ds4_server.c:6843-6863).
pub fn parse_generated(text: &str, close: ThinkingClose) -> ParsedMessage {
    let body = text.strip_prefix(THINK_OPEN).unwrap_or(text);
    if let Some(at) = body.find(THINK_CLOSE) {
        return ParsedMessage {
            reasoning: Some(body[..at].to_owned()),
            content: body[at + THINK_CLOSE.len()..].to_owned(),
        };
    }
    match close {
        ThinkingClose::Required => ParsedMessage {
            reasoning: Some(body.to_owned()),
            content: String::new(),
        },
        ThinkingClose::Optional => ParsedMessage {
            content: text.to_owned(),
            reasoning: None,
        },
    }
}

/// Prompt text for replaying a generated turn: replace the trailing `[THINK]`
/// with the answer and close the turn with `</s>`. Mirrors the Mistral 5
/// branch of `build_thinking_visible_text` (ds4_server.c:13067-13082); returns
/// `None` when thinking is disabled or the prompt lacks the opening tag.
pub fn thinking_visible_text(prompt: &str, content: &str, think: ChatThinkMode) -> Option<String> {
    if think == ChatThinkMode::None {
        return None;
    }
    let prefix = prompt.strip_suffix(THINK_OPEN)?;
    Some(format!("{prefix}{content}{TURN_END}"))
}

/// Suffix after a known Mistral 5 model id, including the `mistralai/` or
/// `mistral/` vendor prefix (ds4_server.c:1186-1200). `Some("")` is the bare
/// id; `None` is not a Mistral 5 alias at all.
pub fn alias_suffix(model: &str) -> Option<&str> {
    let model = ALIAS_PREFIXES
        .iter()
        .find_map(|prefix| model.strip_prefix(prefix))
        .unwrap_or(model);
    MODEL_IDS.iter().find_map(|base| model.strip_prefix(base))
}

/// True for a bare Mistral 5 id or one carrying a recognized thinking suffix
/// (ds4_server.c:1258-1261).
pub fn alias_known(id: &str) -> bool {
    alias_suffix(id).is_some_and(|suffix| {
        suffix.is_empty()
            || THINK_DISABLE_SUFFIXES.contains(&suffix)
            || suffix == THINK_ENABLE_SUFFIX
    })
}

/// `-chat`, `-no-think` and `-nothink` disable thinking for a Mistral 5 alias
/// (ds4_server.c:1202-1220).
pub fn alias_disables_thinking(model: &str) -> bool {
    alias_suffix(model).is_some_and(|suffix| THINK_DISABLE_SUFFIXES.contains(&suffix))
}

/// `-reasoner` enables thinking for a Mistral 5 alias (ds4_server.c:1223-1235).
pub fn alias_enables_thinking(model: &str) -> bool {
    alias_suffix(model) == Some(THINK_ENABLE_SUFFIX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: Role, content: &str) -> Message {
        Message {
            role,
            content: content.to_owned(),
            reasoning: String::new(),
        }
    }

    fn assistant(reasoning: &str, content: &str) -> Message {
        Message {
            role: Role::Assistant,
            content: content.to_owned(),
            reasoning: reasoning.to_owned(),
        }
    }

    #[test]
    fn role_names() {
        assert_eq!(Role::from_name("system"), Some(Role::System));
        assert_eq!(Role::from_name("developer"), Some(Role::Developer));
        assert_eq!(Role::from_name("user"), Some(Role::User));
        assert_eq!(Role::from_name("assistant"), Some(Role::Assistant));
        assert_eq!(Role::from_name("tool"), Some(Role::Tool));
        assert_eq!(Role::from_name("other"), None);
    }

    #[test]
    fn render_no_system_no_tools() {
        let messages = [
            msg(Role::User, "hi"),
            assistant("", "there"),
            msg(Role::User, "again"),
        ];
        assert_eq!(
            render_prompt(&messages, None, ChatThinkMode::None),
            "<s>[INST]hi[/INST]there</s>[INST]again[/INST]"
        );
    }

    #[test]
    fn render_system_developer_and_tool_schemas() {
        let messages = [
            msg(Role::System, "sys"),
            msg(Role::Developer, "dev"),
            msg(Role::User, "hi"),
        ];
        assert_eq!(
            render_prompt(&messages, Some("{\"tools\":[]}"), ChatThinkMode::None),
            "<s>[SYSTEM_PROMPT]sys\n\ndev\n\n{\"tools\":[]}[/SYSTEM_PROMPT][INST]hi[/INST]"
        );
    }

    #[test]
    fn render_tool_schema_without_system() {
        let messages = [msg(Role::User, "hi")];
        assert_eq!(
            render_prompt(&messages, Some("schema"), ChatThinkMode::None),
            "<s>[SYSTEM_PROMPT]schema[/SYSTEM_PROMPT][INST]hi[/INST]"
        );
    }

    #[test]
    fn render_empty_tool_schema_is_absent() {
        let messages = [msg(Role::User, "hi")];
        assert_eq!(
            render_prompt(&messages, Some(""), ChatThinkMode::None),
            "<s>[INST]hi[/INST]"
        );
        assert_eq!(
            render_prompt(&messages, None, ChatThinkMode::None),
            render_prompt(&messages, Some(""), ChatThinkMode::None)
        );
    }

    #[test]
    fn render_system_messages_aggregate_out_of_order() {
        let messages = [
            msg(Role::User, "hi"),
            msg(Role::System, "s"),
            msg(Role::User, "bye"),
        ];
        assert_eq!(
            render_prompt(&messages, None, ChatThinkMode::None),
            "<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][INST]hi[/INST][INST]bye[/INST]"
        );
    }

    #[test]
    fn render_tool_results() {
        let messages = [
            msg(Role::User, "u"),
            msg(Role::Tool, "r1"),
            msg(Role::Tool, "r2"),
            assistant("", "a"),
        ];
        assert_eq!(
            render_prompt(&messages, None, ChatThinkMode::None),
            "<s>[INST]u[/INST][TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]a</s>"
        );
    }

    #[test]
    fn render_assistant_reasoning() {
        let messages = [
            msg(Role::User, "q"),
            assistant("why", "answer"),
            msg(Role::User, "q2"),
        ];
        assert_eq!(
            render_prompt(&messages, None, ChatThinkMode::None),
            "<s>[INST]q[/INST][THINK]why[/THINK]answer</s>[INST]q2[/INST]"
        );
        let reasoning_only = [assistant("why", "")];
        assert_eq!(
            render_prompt(&reasoning_only, None, ChatThinkMode::None),
            "<s>[THINK]why[/THINK]</s>"
        );
        let content_only = [assistant("", "answer")];
        assert_eq!(
            render_prompt(&content_only, None, ChatThinkMode::None),
            "<s>answer</s>"
        );
    }

    #[test]
    fn render_trailing_think_when_enabled() {
        let messages = [msg(Role::User, "hi")];
        assert_eq!(
            render_prompt(&messages, None, ChatThinkMode::None),
            "<s>[INST]hi[/INST]"
        );
        for (mode, effort) in [
            (ChatThinkMode::Low, "low"),
            (ChatThinkMode::High, "high"),
            (ChatThinkMode::Max, "max"),
        ] {
            assert_eq!(
                render_prompt(&messages, None, mode),
                format!(
                    "<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]hi[/INST][THINK]"
                )
            );
        }
        assert_eq!(
            render_prompt(&[], None, ChatThinkMode::High),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][THINK]"
        );
    }

    #[test]
    fn parse_closed_thinking() {
        let parsed = parse_generated("[THINK]why[/THINK]answer", ThinkingClose::Optional);
        assert_eq!(parsed.reasoning.as_deref(), Some("why"));
        assert_eq!(parsed.content, "answer");
        let required = parse_generated("[THINK]why[/THINK]answer", ThinkingClose::Required);
        assert_eq!(required, parsed);
    }

    #[test]
    fn parse_close_without_leading_open() {
        let parsed = parse_generated("why[/THINK]answer", ThinkingClose::Optional);
        assert_eq!(parsed.reasoning.as_deref(), Some("why"));
        assert_eq!(parsed.content, "answer");
    }

    #[test]
    fn parse_without_think_marker() {
        let optional = parse_generated("plain", ThinkingClose::Optional);
        assert_eq!(optional.reasoning, None);
        assert_eq!(optional.content, "plain");
        let required = parse_generated("plain", ThinkingClose::Required);
        assert_eq!(required.reasoning.as_deref(), Some("plain"));
        assert_eq!(required.content, "");
    }

    #[test]
    fn parse_unclosed_thinking() {
        let optional = parse_generated("[THINK]partial", ThinkingClose::Optional);
        assert_eq!(optional.reasoning, None);
        assert_eq!(optional.content, "[THINK]partial");
        let required = parse_generated("[THINK]partial", ThinkingClose::Required);
        assert_eq!(required.reasoning.as_deref(), Some("partial"));
        assert_eq!(required.content, "");
    }

    #[test]
    fn parse_empty_and_extra_close() {
        let closed = parse_generated("[THINK][/THINK]done", ThinkingClose::Optional);
        assert_eq!(closed.reasoning.as_deref(), Some(""));
        assert_eq!(closed.content, "done");
        let empty_required = parse_generated("", ThinkingClose::Required);
        assert_eq!(empty_required.reasoning.as_deref(), Some(""));
        assert_eq!(empty_required.content, "");
        let empty_optional = parse_generated("", ThinkingClose::Optional);
        assert_eq!(empty_optional.reasoning, None);
        assert_eq!(empty_optional.content, "");
        let extra = parse_generated("[THINK]a[/THINK]b[/THINK]c", ThinkingClose::Optional);
        assert_eq!(extra.reasoning.as_deref(), Some("a"));
        assert_eq!(extra.content, "b[/THINK]c");
    }

    #[test]
    fn visible_text_replaces_trailing_think() {
        assert_eq!(
            thinking_visible_text("<s>[INST]q[/INST][THINK]", "answer", ChatThinkMode::High)
                .as_deref(),
            Some("<s>[INST]q[/INST]answer</s>")
        );
        assert_eq!(
            thinking_visible_text("<s>[INST]q[/INST][THINK]", "", ChatThinkMode::Low).as_deref(),
            Some("<s>[INST]q[/INST]</s>")
        );
        assert_eq!(
            thinking_visible_text("<s>[INST]q[/INST]", "answer", ChatThinkMode::High),
            None
        );
        assert_eq!(
            thinking_visible_text("<s>[INST]q[/INST][THINK]", "answer", ChatThinkMode::None),
            None
        );
    }

    #[test]
    fn alias_suffix_rules() {
        assert_eq!(alias_suffix("mistral-5-nano"), Some(""));
        assert_eq!(alias_suffix("mistral-5-flash-chat"), Some("-chat"));
        assert_eq!(alias_suffix("mistral-5-mini-nothink"), Some("-nothink"));
        assert_eq!(
            alias_suffix("mistralai/mistral-5-nano-reasoner"),
            Some("-reasoner")
        );
        assert_eq!(
            alias_suffix("mistral/mistral-5-flash-no-think"),
            Some("-no-think")
        );
        assert_eq!(alias_suffix("mistral-5"), None);
        assert_eq!(alias_suffix("other-model"), None);
    }

    #[test]
    fn alias_thinking_suffixes() {
        for id in [
            "mistral-5-nano",
            "mistralai/mistral-5-flash",
            "mistral/mistral-5-mini",
        ] {
            assert!(alias_known(id));
            assert!(!alias_disables_thinking(id));
            assert!(!alias_enables_thinking(id));
        }
        for id in [
            "mistral-5-nano-chat",
            "mistral-5-flash-no-think",
            "mistral-5-mini-nothink",
            "mistralai/mistral-5-nano-chat",
            "mistral/mistral-5-flash-nothink",
        ] {
            assert!(alias_known(id));
            assert!(alias_disables_thinking(id));
            assert!(!alias_enables_thinking(id));
        }
        for id in [
            "mistral-5-nano-reasoner",
            "mistralai/mistral-5-flash-reasoner",
        ] {
            assert!(alias_known(id));
            assert!(alias_enables_thinking(id));
            assert!(!alias_disables_thinking(id));
        }
        assert!(!alias_known("mistral-5-nano-unknown"));
        assert!(!alias_known("mistral-5"));
        assert!(!alias_disables_thinking("qwen4-35b-a3b-chat"));
        assert!(!alias_enables_thinking("other-reasoner"));
    }
}
