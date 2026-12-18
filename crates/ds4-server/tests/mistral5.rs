//! Mistral 5 server carriage: PR 1421 `ds4_server.c` render/parse rules.

use ds4_server::generate::{chat_format_for_syntax, generation_blocked};
use ds4_server::tools::parse_generated_for_model_id;
use ds4_server::{
    parse_chat_request, render_chat, syntax_for_model_id, think_end, think_start, ChatMsg,
    ChatFormat, ModelSyntax, ParseEnv, SemAccum, ThinkMode,
};

const NANO: i32 = 30;

#[test]
fn variants_map_to_mistral5_syntax_and_format() {
    for id in [30, 31, 32] {
        let syntax = syntax_for_model_id(id);
        assert_eq!(syntax, ModelSyntax::Mistral5);
        assert_eq!(chat_format_for_syntax(syntax), ChatFormat::Mistral5);
    }
    assert_eq!(think_start(ChatFormat::Mistral5), "[THINK]");
    assert_eq!(think_end(ChatFormat::Mistral5), "[/THINK]");
}

#[test]
fn render_matches_mistral5_protocol() {
    let messages = vec![
        ChatMsg {
            role: "user".into(),
            content: "hi".into(),
            ..Default::default()
        },
        ChatMsg {
            role: "system".into(),
            content: "be brief".into(),
            ..Default::default()
        },
        ChatMsg {
            role: "developer".into(),
            content: "more".into(),
            ..Default::default()
        },
        ChatMsg {
            role: "assistant".into(),
            reasoning: "why".into(),
            content: "ok".into(),
            ..Default::default()
        },
        ChatMsg {
            role: "tool".into(),
            content: "42".into(),
            ..Default::default()
        },
    ];
    let rendered = render_chat(ModelSyntax::Mistral5, &messages, "{\"name\":\"x\"}", ThinkMode::High)
        .unwrap();
    assert_eq!(
        String::from_utf8(rendered).unwrap(),
        "<s>[SYSTEM_PROMPT]be brief\n\nmore\n\n{\"name\":\"x\"}[/SYSTEM_PROMPT]\
         [INST]hi[/INST][THINK]why[/THINK]ok</s>[TOOL_RESULTS]42[/TOOL_RESULTS][THINK]"
    );
    let plain = render_chat(ModelSyntax::Mistral5, &messages[..1], "", ThinkMode::None).unwrap();
    assert_eq!(String::from_utf8(plain).unwrap(), "<s>[INST]hi[/INST]");
}

#[test]
fn parse_splits_think_only() {
    let closed = parse_generated_for_model_id(NANO, b"[THINK]why[/THINK]ok", true, &[]);
    assert!(closed.ok);
    assert_eq!(closed.reasoning, b"why");
    assert_eq!(closed.content, b"ok");
    assert!(closed.calls.is_empty());

    let open = parse_generated_for_model_id(NANO, b"[THINK]still thinking", true, &[]);
    assert!(open.ok);
    assert_eq!(open.reasoning, b"still thinking");
    assert!(open.content.is_empty());

    let plain = parse_generated_for_model_id(NANO, b"answer", false, &[]);
    assert!(plain.ok);
    assert!(plain.reasoning.is_empty());
    assert_eq!(plain.content, b"answer");

    let no_open = parse_generated_for_model_id(NANO, b"why[/THINK]ok", false, &[]);
    assert_eq!(no_open.reasoning, b"why");
    assert_eq!(no_open.content, b"ok");
}

#[test]
fn required_tool_choice_is_rejected() {
    let parsed = parse_chat_request(
        &ParseEnv::default(),
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"required"}"#,
    )
    .unwrap();
    assert!(generation_blocked(&parsed, NANO).is_some());
}

#[test]
fn sem_accum_tracks_mistral5_think_tokens() {
    let prompt = b"<s>[INST]q[/INST][THINK]";
    let mut acc = SemAccum::init(true, false, true, ChatFormat::Mistral5, prompt);
    acc.feed(b"abc", &[]);
    acc.feed(b"[/THINK]", &[]);
    acc.feed(b"answer", &[]);
    assert_eq!(acc.reasoning_tokens, 2);
}
