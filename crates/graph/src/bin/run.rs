//! M8 end-to-end: load a Qwen3 / Qwen3-MoE GGUF, tokenize a prompt, prefill, then greedy
//! decode with streaming output.
//!
//! Usage: `vulkan-llm-run --model <file.gguf> [--prompt <text>] [--chat] [-n <tokens>]
//!         [--ctx <len>] [--batch <prefill chunk>] [--ids] [--no-tuned]`

use anyhow::{bail, Context, Result};
use std::io::Write;
use std::time::Instant;

use vulkan_llm_gguf::tokenizer::Tokenizer;
use vulkan_llm_gguf::GgufFile;
use vulkan_llm_graph::{argmax, Model, Session, SessionConfig};
use vulkan_llm_kernels::profile::KernelProfiles;
use vulkan_llm_runtime::{validation_issue_count, DeviceContext};

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let mut model_path = None;
    let mut prompt = String::from("The capital of France is");
    let mut chat = false;
    let mut n_predict = 64usize;
    let mut cfg = SessionConfig::default();
    let mut show_ids = false;
    let mut show_top = 0usize;
    let mut tuned = true;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--model" | "-m" => model_path = Some(value()?),
            "--prompt" | "-p" => prompt = value()?,
            "--chat" => chat = true,
            "-n" => n_predict = value()?.parse()?,
            "--ctx" => cfg.ctx_len = value()?.parse()?,
            "--batch" => cfg.max_batch = value()?.parse()?,
            "--ids" => show_ids = true,
            "--top" => show_top = value()?.parse()?,
            "--no-tuned" => tuned = false,
            "-h" | "--help" => {
                println!(
                    "usage: vulkan-llm-run --model <file.gguf> [--prompt <text>] [--chat] [-n N] \
                     [--ctx LEN] [--batch N] [--ids] [--no-tuned]"
                );
                return Ok(());
            }
            other => bail!("unknown argument {other:?}"),
        }
    }
    let model_path = model_path.context("--model is required")?;

    let gguf = GgufFile::open(&model_path)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let text = if chat {
        // Qwen3 chat format. Thinking models (template mentions <think>) get an empty think
        // block = non-thinking mode; Qwen3-Coder has no think block.
        let thinks = gguf
            .get("tokenizer.chat_template")
            .and_then(vulkan_llm_gguf::Value::as_str)
            .is_some_and(|t| t.contains("<think>"));
        let think = if thinks { "<think>\n\n</think>\n\n" } else { "" };
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{think}")
    } else {
        prompt.clone()
    };
    let ids = tok.encode(&text, true);
    if show_ids {
        eprintln!("prompt ids ({}): {ids:?}", ids.len());
    }

    let ctx = DeviceContext::bootstrap()?;
    let profiles = if tuned { KernelProfiles::load_for(&ctx)? } else { KernelProfiles::empty() };
    let t_load = Instant::now();
    let model = Model::load(&ctx, &gguf)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let c = &model.cfg;
    eprintln!(
        "model: {:?}, {} layers, dim {}, heads {}/{}, vocab {}{} — {:.2} GiB in {:.1}s",
        c.arch,
        c.n_layer,
        c.dim,
        c.n_head,
        c.n_kv_head,
        c.vocab,
        if c.n_expert > 0 { format!(", experts {} (top {})", c.n_expert, c.n_expert_used) } else { String::new() },
        model.weight_bytes as f64 / (1u64 << 30) as f64,
        load_s
    );
    let mut session = Session::new(&ctx, &model, &profiles, cfg)?;

    print!("{text}");
    std::io::stdout().flush()?;
    let t0 = Instant::now();
    let mut logits = session.forward(&ids)?;
    if show_top > 0 {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        for &i in &order[..show_top] {
            eprintln!("  top: {:>8} {:>10.4} {:?}", i, logits[i], tok.decode(&[i as u32], true));
        }
    }
    let prefill_s = t0.elapsed().as_secs_f64();
    let prefill_gpu = session.last_gpu_ns.unwrap_or(0.0) / 1e9;

    let mut generated = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    let t1 = Instant::now();
    let mut decode_gpu = 0.0;
    for _ in 0..n_predict {
        let next = argmax(&logits);
        if tok.is_eog(next) {
            break;
        }
        generated.push(next);
        pending.extend(tok.token_bytes(next, false));
        // Print whatever is valid UTF-8 so far (tokens can split multi-byte chars).
        match std::str::from_utf8(&pending) {
            Ok(s) => {
                print!("{s}");
                pending.clear();
            }
            Err(e) if e.error_len().is_some() => {
                print!("{}", String::from_utf8_lossy(&pending));
                pending.clear();
            }
            Err(_) => {}
        }
        std::io::stdout().flush()?;
        if session.pos >= session.ctx_len() {
            break;
        }
        logits = session.forward(&[next])?;
        decode_gpu += session.last_gpu_ns.unwrap_or(0.0) / 1e9;
    }
    let decode_s = t1.elapsed().as_secs_f64();
    println!();
    if show_ids {
        eprintln!("generated ids ({}): {generated:?}", generated.len());
    }
    let n = generated.len().max(1) as f64;
    eprintln!(
        "prefill: {} tokens in {:.3}s ({:.1} tok/s; GPU {:.1} tok/s)",
        ids.len(),
        prefill_s,
        ids.len() as f64 / prefill_s,
        ids.len() as f64 / prefill_gpu.max(1e-9)
    );
    eprintln!(
        "decode:  {} tokens in {:.3}s ({:.1} tok/s; GPU {:.1} tok/s)",
        generated.len(),
        decode_s,
        n / decode_s,
        n / decode_gpu.max(1e-9)
    );
    drop(session);
    drop(model);
    drop(ctx);
    let issues = validation_issue_count();
    if issues > 0 {
        bail!("{issues} validation warning(s)/error(s)");
    }
    Ok(())
}
