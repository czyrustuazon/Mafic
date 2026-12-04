//! M14: OpenAI-compatible server.
//!
//! `vulkan-llm-serve --model <file.gguf> [--host 127.0.0.1] [--port 8080] [--ctx 4096]
//!  [--parallel 4] [--batch 2048] [--vram-budget 16G] [--alias NAME] [--no-tuned]`
//!
//! Routes: `POST /v1/chat/completions`, `POST /v1/completions` (both with `stream`),
//! `GET /v1/models`, `GET /health`.

mod engine;
mod http;
mod sample;
mod template;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value as Json};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use engine::{Engine, EngineConfig, Event, Job};
use sample::SampleParams;
use template::ChatTemplate;
use vulkan_llm_gguf::tokenizer::Tokenizer;
use vulkan_llm_gguf::GgufFile;
use vulkan_llm_graph::SessionConfig;

struct App {
    engine: Engine,
    tok: Arc<Tokenizer>,
    template: ChatTemplate,
    model_id: String,
    next_id: AtomicU64,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let mut model_path = None;
    let (mut host, mut port) = (String::from("127.0.0.1"), 8080u16);
    let mut alias = None;
    let mut cfg = EngineConfig { session: SessionConfig { n_seq: 4, ..SessionConfig::default() }, vram_budget: None, tuned: true };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--model" | "-m" => model_path = Some(value()?),
            "--host" => host = value()?,
            "--port" => port = value()?.parse()?,
            "--ctx" | "-c" => cfg.session.ctx_len = value()?.parse()?,
            "--parallel" | "-np" => cfg.session.n_seq = value()?.parse()?,
            "--batch" | "-b" => cfg.session.max_batch = value()?.parse()?,
            "--vram-budget" => cfg.vram_budget = Some(vulkan_llm_runtime::parse_size(&value()?)?),
            "--alias" => alias = Some(value()?),
            "--no-tuned" => cfg.tuned = false,
            "-h" | "--help" => {
                println!(
                    "usage: vulkan-llm-serve --model <file.gguf> [--host H] [--port P] [--ctx LEN] [--parallel N] \
                     [--batch N] [--vram-budget SIZE] [--alias NAME] [--no-tuned]"
                );
                return Ok(());
            }
            other => bail!("unknown argument {other:?}"),
        }
    }
    let model_path = model_path.context("--model is required")?;
    let gguf = GgufFile::open(&model_path)?;
    let tok = Arc::new(Tokenizer::from_gguf(&gguf)?);
    let template = ChatTemplate::from_gguf(&gguf)?;
    let model_id = alias.unwrap_or_else(|| {
        std::path::Path::new(&model_path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into())
    });
    let (n_seq, ctx_len) = (cfg.session.n_seq, cfg.session.ctx_len);
    let engine = Engine::start(gguf, tok.clone(), cfg)?;
    let app = Arc::new(App { engine, tok, template, model_id, next_id: AtomicU64::new(0) });

    let listener = TcpListener::bind((host.as_str(), port)).with_context(|| format!("bind {host}:{port}"))?;
    log::info!("serving {} on http://{host}:{port} ({n_seq} slots × {ctx_len} tokens)", app.model_id);
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let app = app.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle(&app, &stream) {
                log::warn!("connection: {e:#}");
            }
        });
    }
    Ok(())
}

/// An error reported to the client as an OpenAI error object.
struct ApiError(u16, String);

fn bad(msg: impl Into<String>) -> ApiError {
    ApiError(400, msg.into())
}

fn handle(app: &App, stream: &TcpStream) -> Result<()> {
    let req = match http::read_request(stream) {
        Ok(r) => r,
        Err(e) => {
            let _ = http::respond_json(stream, 400, &error_json(&format!("{e:#}")));
            return Err(e);
        }
    };
    let result = match (req.method.as_str(), req.path.as_str()) {
        ("OPTIONS", _) => return Ok(http::respond(stream, 204, "text/plain", b"")?),
        ("GET", "/health") => return Ok(http::respond_json(stream, 200, &json!({"status": "ok"}))?),
        ("GET", "/v1/models" | "/models") => {
            let m = json!({"object": "list", "data": [{"id": app.model_id, "object": "model", "created": now(), "owned_by": "vulkan-llm"}]});
            return Ok(http::respond_json(stream, 200, &m)?);
        }
        ("POST", "/v1/chat/completions" | "/chat/completions") => generate(app, stream, &req.body, true),
        ("POST", "/v1/completions" | "/completions") => generate(app, stream, &req.body, false),
        (_, "/health" | "/v1/models" | "/models" | "/v1/chat/completions" | "/chat/completions" | "/v1/completions" | "/completions") => {
            Err(ApiError(405, format!("{} not allowed on {}", req.method, req.path)))
        }
        _ => Err(ApiError(404, format!("no route {} {}", req.method, req.path))),
    };
    if let Err(ApiError(status, msg)) = result {
        http::respond_json(stream, status, &error_json(&msg))?;
    }
    Ok(())
}

fn error_json(msg: &str) -> Json {
    json!({"error": {"message": msg, "type": "invalid_request_error"}})
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Run one chat (`chat`) or text completion and write the response (JSON or SSE).
fn generate(app: &App, stream: &TcpStream, body: &[u8], chat: bool) -> Result<(), ApiError> {
    let body: Json = serde_json::from_slice(body).map_err(|e| bad(format!("invalid JSON: {e}")))?;
    let prompt = if chat {
        let messages = body.get("messages").and_then(Json::as_array).ok_or_else(|| bad("messages must be an array"))?;
        if messages.is_empty() {
            return Err(bad("messages is empty"));
        }
        // Template variables: llama-server's chat_template_kwargs, plus tools.
        let mut extra = body.get("chat_template_kwargs").and_then(Json::as_object).cloned().unwrap_or_default();
        if let Some(tools) = body.get("tools").filter(|t| !t.is_null()) {
            extra.insert("tools".into(), tools.clone());
        }
        let text = app.template.render(messages, &extra).map_err(|e| bad(format!("{e:#}")))?;
        app.tok.encode(&text, true)
    } else {
        match body.get("prompt") {
            Some(Json::String(s)) => app.tok.encode(s, true),
            Some(Json::Array(a)) if !a.is_empty() && a.iter().all(Json::is_u64) => a.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect(),
            Some(Json::Array(a)) if a.len() == 1 && a[0].is_string() => app.tok.encode(a[0].as_str().unwrap_or(""), true),
            _ => return Err(bad("prompt must be a string or an array of token ids")),
        }
    };
    let vocab = app.tok.vocab_size() as u64;
    if let Some(&t) = prompt.iter().find(|&&t| t as u64 >= vocab) {
        return Err(bad(format!("token id {t} out of range")));
    }
    let ctx_len = app.engine.ctx_len;
    if prompt.is_empty() || prompt.len() as u32 >= ctx_len {
        return Err(bad(format!("prompt is {} tokens; the context is {ctx_len}", prompt.len())));
    }
    let (params, max_tokens, stop) = gen_params(&body, ctx_len - prompt.len() as u32)?;
    let streaming = body.get("stream").and_then(Json::as_bool).unwrap_or(false);
    let include_usage = body.pointer("/stream_options/include_usage").and_then(Json::as_bool).unwrap_or(false);

    let (tx, rx) = mpsc::channel();
    app.engine.submit(Job { prompt, params, max_tokens, stop, events: tx }).map_err(|e| ApiError(503, format!("{e:#}")))?;
    let id = format!("{}-{:x}{:04x}", if chat { "chatcmpl" } else { "cmpl" }, now(), app.next_id.fetch_add(1, Ordering::Relaxed));
    let (created, model) = (now(), app.model_id.as_str());
    let object = match (chat, streaming) {
        (true, false) => "chat.completion",
        (true, true) => "chat.completion.chunk",
        (false, _) => "text_completion",
    };
    let choice = |text: Option<&str>, finish: Option<&str>| -> Json {
        if chat {
            let mut c = if streaming {
                let delta = match text {
                    Some(t) => json!({"content": t}),
                    None => json!({}),
                };
                json!({"index": 0, "delta": delta})
            } else {
                json!({"index": 0, "message": {"role": "assistant", "content": text.unwrap_or("")}})
            };
            c["finish_reason"] = json!(finish);
            c
        } else {
            json!({"index": 0, "text": text.unwrap_or(""), "logprobs": null, "finish_reason": finish})
        }
    };
    let envelope = |choices: Json| json!({"id": id, "object": object, "created": created, "model": model, "choices": choices});
    let usage = |f: &engine::Finish| {
        json!({"prompt_tokens": f.prompt_tokens, "completion_tokens": f.completion_tokens, "total_tokens": f.prompt_tokens + f.completion_tokens})
    };

    if !streaming {
        let mut text = String::new();
        for ev in rx {
            match ev {
                Event::Text(t) => text.push_str(&t),
                Event::Error(e) => return Err(ApiError(500, e)),
                Event::Done(f) => {
                    let mut r = envelope(json!([choice(Some(&text), Some(f.reason))]));
                    r["usage"] = usage(&f);
                    let _ = http::respond_json(stream, 200, &r);
                    return Ok(());
                }
            }
        }
        return Err(ApiError(500, "engine dropped the request".into()));
    }

    // Streaming: a write error means the client left; returning drops `rx`, and the engine
    // frees the slot on its next send.
    let send = |v: Json| http::event(stream, &v.to_string()).is_ok();
    if http::start_events(stream).is_err() {
        return Ok(());
    }
    if chat && !send(envelope(json!([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]))) {
        return Ok(());
    }
    for ev in rx {
        match ev {
            Event::Text(t) => {
                if !send(envelope(json!([choice(Some(&t), None)]))) {
                    return Ok(());
                }
            }
            Event::Error(e) => {
                send(error_json(&e));
                break;
            }
            Event::Done(f) => {
                let mut last = envelope(json!([choice(None, Some(f.reason))]));
                if !include_usage {
                    last["usage"] = usage(&f); // llama-server sends it on the final chunk too
                }
                send(last);
                if include_usage {
                    let mut u = envelope(json!([]));
                    u["usage"] = usage(&f);
                    send(u);
                }
                break;
            }
        }
    }
    let _ = http::event(stream, "[DONE]");
    Ok(())
}

/// Sampling settings, max tokens and stop strings of a request. `room` = context left after
/// the prompt.
fn gen_params(b: &Json, room: u32) -> Result<(SampleParams, u32, Vec<String>), ApiError> {
    let mut p = SampleParams::default();
    let f = |k: &str| b.get(k).filter(|v| !v.is_null());
    let num = |k: &str| -> Result<Option<f64>, ApiError> {
        match f(k) {
            None => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| bad(format!("{k} must be a number"))),
        }
    };
    if let Some(n) = num("n")? {
        if n != 1.0 {
            return Err(bad("only n = 1 is supported"));
        }
    }
    if let Some(t) = num("temperature")? {
        p.temperature = t as f32;
    }
    if let Some(v) = num("top_p")? {
        p.top_p = v as f32;
    }
    if let Some(v) = num("top_k")? {
        p.top_k = v.max(0.0) as usize;
    }
    if let Some(v) = num("min_p")? {
        p.min_p = v as f32;
    }
    if let Some(v) = num("presence_penalty")? {
        p.presence_penalty = v as f32;
    }
    if let Some(v) = num("frequency_penalty")? {
        p.frequency_penalty = v as f32;
    }
    if let Some(v) = num("seed")? {
        p.seed = Some(v as i64 as u64);
    }
    let max = match num("max_completion_tokens")?.or(num("max_tokens")?) {
        Some(m) if m >= 1.0 => (m as u64).min(room as u64) as u32,
        Some(_) => return Err(bad("max_tokens must be ≥ 1")),
        None => room,
    };
    let stop = match f("stop") {
        None => Vec::new(),
        Some(Json::String(s)) => vec![s.clone()],
        Some(Json::Array(a)) => a.iter().map(|s| s.as_str().map(str::to_owned).ok_or_else(|| bad("stop must be strings"))).collect::<Result<_, _>>()?,
        Some(_) => return Err(bad("stop must be a string or an array")),
    };
    Ok((p, max, stop.into_iter().filter(|s| !s.is_empty()).collect()))
}
