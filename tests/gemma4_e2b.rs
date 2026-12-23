use rusting_strata::chat::{Json, Msg, Template};
use rusting_strata::gguf::Gguf;
use rusting_strata::tokenizer::Tokenizer;
use std::path::PathBuf;

fn model() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("refs/GGUF/gemma-4-E2B-it-UD-IQ2_M.gguf")
}

#[test]
#[ignore = "needs refs/GGUF/gemma-4-E2B-it-UD-IQ2_M.gguf"]
fn gemma4_gguf_template_is_recognised() {
    let g = Gguf::open(&model()).unwrap();
    assert_eq!(g.get("general.architecture").unwrap().as_str().unwrap(), "gemma4");
    let tpl = g.get("tokenizer.chat_template").unwrap().as_str().unwrap();
    assert!(tpl.contains("<|tool_call>call:"), "chat_template contains Gemma 4 tool-call marker");
    let t = Template::detect(Some(tpl));
    assert!(matches!(t, Template::Gemma4), "template family is detected as Gemma4, got {t:?}");
}

#[test]
#[ignore = "needs refs/GGUF/gemma-4-E2B-it-UD-IQ2_M.gguf"]
fn gemma4_prompt_tokenizes() {
    let g = Gguf::open(&model()).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let tools: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"get_time","description":"Get current time","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#).unwrap();
    let prompt = Template::Gemma4.render(&[Msg::new("user", "What time is it in London?")], &tools, false, false, true);
    // Special tokens must be tokenizable; this fails if the prompt contains unknown text.
    let ids = tok.encode_special(&prompt, false).unwrap();
    assert!(!ids.is_empty());
    let decoded = tok.decode(&ids).unwrap();
    // Gemma's tokenizer may add a leading space; the semantic content must round-trip.
    assert!(decoded.contains("What time is it in London?"));
    assert!(decoded.contains("<|tool>"));
}
