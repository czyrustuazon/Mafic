//! Chat templates: the GGUF's `tokenizer.chat_template` (Hugging Face Jinja) rendered with
//! minijinja, set up like transformers (trim_blocks, lstrip_blocks, Python string methods).
//! Without a template, ChatML.

use anyhow::{Context, Result};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::Value as Json;

use vulkan_llm_gguf::GgufFile;

pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
    /// Source mentions `<think>` (Qwen3 thinking models).
    #[cfg_attr(not(test), allow(dead_code))]
    pub thinks: bool,
}

const CHATML: &str = "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
                      {%- if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

impl ChatTemplate {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let src = g.get("tokenizer.chat_template").and_then(vulkan_llm_gguf::Value::as_str);
        if src.is_none() {
            log::warn!("GGUF has no tokenizer.chat_template; using ChatML");
        }
        let token = |key: &str| -> String {
            let id = g.get(key).and_then(vulkan_llm_gguf::Value::as_u64);
            let toks = g.get("tokenizer.ggml.tokens").and_then(vulkan_llm_gguf::Value::as_array);
            match (id, toks) {
                (Some(i), Some(t)) => t.get(i as usize).and_then(|v| v.as_str()).unwrap_or("").to_owned(),
                _ => String::new(),
            }
        };
        Self::new(src.unwrap_or(CHATML), token("tokenizer.ggml.bos_token_id"), token("tokenizer.ggml.eos_token_id"))
    }

    pub fn new(src: &str, bos: String, eos: String) -> Result<Self> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
        env.add_function("strftime_now", |fmt: String| -> String { strftime_now(&fmt) });
        env.add_template_owned("chat", src.to_owned()).context("chat template does not compile")?;
        Ok(Self { env, bos, eos, thinks: src.contains("<think>") })
    }

    /// Render `messages` (OpenAI shape) with the generation prompt. `extra` holds additional
    /// template variables (`tools`, `enable_thinking`, ...).
    pub fn render(&self, messages: &[Json], extra: &serde_json::Map<String, Json>) -> Result<String> {
        let mut ctx = extra.clone();
        ctx.insert("messages".into(), Json::Array(messages.iter().map(normalize_message).collect()));
        ctx.insert("add_generation_prompt".into(), Json::Bool(true));
        ctx.insert("bos_token".into(), Json::String(self.bos.clone()));
        ctx.insert("eos_token".into(), Json::String(self.eos.clone()));
        let t = self.env.get_template("chat")?;
        t.render(Value::from_serialize(&ctx)).map_err(|e| anyhow::anyhow!("chat template: {e:#}"))
    }
}

/// OpenAI content parts (`[{type: "text", text}, ...]`) become one string; null content
/// becomes "" (assistant messages with only tool calls).
fn normalize_message(m: &Json) -> Json {
    let mut m = m.clone();
    if let Some(obj) = m.as_object_mut() {
        let content = match obj.get("content") {
            Some(Json::Array(parts)) => Json::String(
                parts.iter().filter_map(|p| p.get("text").and_then(Json::as_str)).collect::<Vec<_>>().join(""),
            ),
            None | Some(Json::Null) => Json::String(String::new()),
            Some(c) => c.clone(),
        };
        obj.insert("content".into(), content);
        // Templates iterate tool_calls[].function.arguments as a mapping; OpenAI sends a
        // JSON string.
        if let Some(Json::Array(calls)) = obj.get_mut("tool_calls") {
            for c in calls {
                if let Some(args) = c.pointer_mut("/function/arguments") {
                    if let Some(parsed) = args.as_str().and_then(|s| serde_json::from_str::<Json>(s).ok()) {
                        *args = parsed;
                    }
                }
            }
        }
    }
    m
}

/// `strftime_now` for the few templates that print today's date: supports %Y %m %d %B %b.
fn strftime_now(fmt: &str) -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() / 86400).unwrap_or(0) as i64;
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let month = MONTHS[(m - 1) as usize];
    fmt.replace("%Y", &y.to_string())
        .replace("%m", &format!("{m:02}"))
        .replace("%d", &format!("{d:02}"))
        .replace("%B", month)
        .replace("%b", &month[..3])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chatml_fallback() {
        let t = ChatTemplate::new(CHATML, String::new(), String::new()).unwrap();
        let msgs = [json!({"role": "system", "content": "Be brief."}), json!({"role": "user", "content": [{"type": "text", "text": "Hi"}]})];
        let s = t.render(&msgs, &Default::default()).unwrap();
        assert_eq!(s, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn python_methods_and_raise() {
        let src = "{% if messages[0].content.startswith('x') %}{{ raise_exception('bad') }}{% endif %}\
                   {{ messages[0].content.split('|')[1].strip() }}";
        let t = ChatTemplate::new(src, String::new(), String::new()).unwrap();
        assert_eq!(t.render(&[json!({"role": "user", "content": "a| b "})], &Default::default()).unwrap(), "b");
        assert!(t.render(&[json!({"role": "user", "content": "x"})], &Default::default()).is_err());
    }

    /// Render the real templates when the models are present (set VULKAN_LLM_TEST_GGUF to a
    /// `;`-separated list of GGUF paths).
    #[test]
    fn gguf_templates_render() {
        let Ok(paths) = std::env::var("VULKAN_LLM_TEST_GGUF") else { return };
        for p in paths.split(';').filter(|p| !p.is_empty()) {
            let g = GgufFile::open(p).unwrap();
            let t = ChatTemplate::from_gguf(&g).unwrap();
            let msgs = [
                json!({"role": "system", "content": "Be brief."}),
                json!({"role": "user", "content": "Hi"}),
                json!({"role": "assistant", "content": "Hello!"}),
                json!({"role": "user", "content": "2+2?"}),
            ];
            let s = t.render(&msgs, &Default::default()).unwrap();
            assert!(s.ends_with("<|im_start|>assistant\n"), "{p}: {s:?}");
            assert!(s.contains("<|im_start|>user\n2+2?<|im_end|>"), "{p}: {s:?}");
            let mut off = serde_json::Map::new();
            off.insert("enable_thinking".into(), json!(false));
            let s = t.render(&msgs, &off).unwrap();
            if t.thinks {
                assert!(s.ends_with("<think>\n\n</think>\n\n"), "{p}: {s:?}");
            }
            println!("{p}:\n{s}");
        }
    }
}
