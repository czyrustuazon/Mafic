//! Multi-sequence throughput, modelled on llama.cpp's `llama-batched-bench` (M13 prep).
//! For each batch size B in `--npl`: B independent sequences are prefilled with `--npp`
//! tokens each (one `prefill_multi`, sequences packed into shared chunks), then `--ntg`
//! decode steps run over all B sequences together (`decode_batch`). Reports prompt and
//! generation throughput (S_PP, S_TG) like llama-batched-bench.
//!
//! `--verify` instead checks correctness: each sequence's greedy tokens from the batched
//! run must match running that sequence alone. Batches below the GEMM threshold (4 rows)
//! use the same GEMV kernels per row as a single sequence, so they must match exactly;
//! larger batches use the tensor-core GEMM (f16 inputs), so near-tie flips are possible.
//!
//! Usage: vulkan-llm-batched --model M [--vram-budget 16G] [--npp 128] [--ntg 128]
//!        [--npl 1,8,16,32] [--batch 2048] [--kv-f32] [--verify] [--no-coopmat] [--profile]
//!        [--json]
//!
//! `--profile` prints the per-dispatch GPU time of 4 batched decode steps per B instead.
//!
//! `--json` prints one JSON object per line on stdout instead of the table (read by
//! `vulkan-llm-repro`): a `setup` record, then one `row` (or `verify`) record per B.
//!
//! `--batch` is the prefill chunk (tokens per forward call), like llama.cpp's `-ub`.

use anyhow::{bail, Context, Result};
use std::time::Instant;

use vulkan_llm_gguf::tokenizer::Tokenizer;
use vulkan_llm_gguf::GgufFile;
use vulkan_llm_graph::{argmax, gemm_min_tokens, Model, ModelConfig, Session, SessionConfig};
use vulkan_llm_kernels::profile::KernelProfiles;
use vulkan_llm_runtime::{parse_size, validation_issue_count, DeviceContext};

const TEXT: &str = include_str!("../../../../parity/prompt3.txt");

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let (mut model_path, mut budget, mut npp, mut ntg) = (None, None, 128usize, 128usize);
    let mut npl: Vec<usize> = vec![1, 8, 16, 32];
    let (mut verify, mut coopmat, mut max_batch, mut kv_f16) = (false, true, 2048u32, true);
    let (mut profile, mut json) = (false, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--model" | "-m" => model_path = Some(val()?),
            "--vram-budget" => budget = Some(parse_size(&val()?)?),
            "--npp" => npp = val()?.parse()?,
            "--ntg" => ntg = val()?.parse()?,
            "--npl" => npl = val()?.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?,
            "--verify" => verify = true,
            "--no-coopmat" => coopmat = false,
            "--batch" => max_batch = val()?.parse()?,
            "--kv-f32" => kv_f16 = false,
            "--profile" => profile = true,
            "--json" => json = true,
            other => bail!("unknown argument {other:?}"),
        }
    }
    let gguf = GgufFile::open(model_path.context("--model is required")?)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let base = tok.encode(TEXT, false);
    let max_b = *npl.iter().max().context("empty --npl")?;
    // Distinct, valid prompts: windows of the tokenized text at different offsets.
    let prompt = |s: usize| -> Vec<u32> { (0..npp).map(|i| base[(s * 17 + i) % base.len()]).collect() };

    let ctx = DeviceContext::bootstrap()?;
    if let Some(b) = budget {
        ctx.memory.set_budget(b)?;
    }
    let profiles = KernelProfiles::load_for(&ctx)?;
    let scfg = SessionConfig { ctx_len: (npp + ntg + 1) as u32, n_seq: max_b as u32, max_batch, coopmat, kv_f16: kv_f16 && coopmat };
    let model = Model::load(&ctx, &gguf, Session::vram_estimate(&ModelConfig::from_gguf(&gguf)?, &scfg))?;
    let mut sess = Session::new(&ctx, &model, &profiles, scfg)?;
    eprintln!("{}", ctx.memory_report());
    if model.plan.cold > 0 {
        eprintln!("residency: {} of {} experts per layer cold (pinned host memory)", model.plan.cold, model.cfg.n_expert);
    }
    if json {
        let setup = serde_json::json!({
            "kind": "setup",
            "device": ctx.device_name().to_string_lossy(),
            "slug": ctx.slug(),
            "fingerprint": ctx.fingerprint(),
            "budget_bytes": ctx.memory.budget(),
            "vram_bytes": ctx.memory.used(),
            "cold_experts": model.plan.cold,
            "n_expert": model.cfg.n_expert,
            "profile_rows": profiles.len(),
            "profile_stale": profiles.stale,
        });
        println!("{setup}");
    }

    // Prefill B sequences, then `steps` batched decode steps; returns per-sequence tokens
    // and (prefill s, decode s).
    let run = |sess: &mut Session, b: usize, steps: usize| -> Result<(Vec<Vec<u32>>, f64, f64)> {
        sess.reset();
        let prompts: Vec<Vec<u32>> = (0..b).map(prompt).collect();
        let refs: Vec<(u32, &[u32])> = prompts.iter().enumerate().map(|(s, p)| (s as u32, p.as_slice())).collect();
        let t0 = Instant::now();
        let mut cur = sess.prefill_multi(&refs)?;
        let t_pp = t0.elapsed().as_secs_f64();
        let mut out: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
        let t1 = Instant::now();
        for _ in 0..steps {
            let rows: Vec<(u32, u32)> = cur.iter().enumerate().map(|(s, &t)| (s as u32, t)).collect();
            cur = sess.decode_batch(&rows)?;
            for (s, &t) in cur.iter().enumerate() {
                out[s].push(t);
            }
        }
        Ok((out, t_pp, t1.elapsed().as_secs_f64()))
    };

    if verify {
        let steps = ntg.min(32);
        let mut all_ok = true;
        for &b in &npl {
            let (batched, _, _) = run(&mut sess, b, steps)?;
            let mut matched = 0;
            for s in 0..b {
                // The same sequence alone (same sequence slot, one row at a time).
                sess.reset();
                let p = prompt(s);
                let logits = sess.forward_seq(s as u32, &p)?;
                let mut t = argmax(&logits);
                let mut alone = vec![t];
                for _ in 0..steps {
                    t = sess.decode_batch(&[(s as u32, t)])?[0];
                    alone.push(t);
                }
                let first_diff = alone.iter().zip(&batched[s]).position(|(a, b)| a != b);
                match first_diff {
                    None => matched += 1,
                    Some(i) => eprintln!("  B={b} seq {s}: first difference at token {i}"),
                }
            }
            // Below the GEMM threshold every row runs the same GEMV as alone.
            let exact_expected = (b as u32) < gemm_min_tokens(coopmat);
            let ok = matched == b || !exact_expected;
            all_ok &= ok;
            if json {
                let rec = serde_json::json!({
                    "kind": "verify", "b": b, "matched": matched, "tokens": steps + 1,
                    "exact_expected": exact_expected,
                });
                println!("{rec}");
                continue;
            }
            println!(
                "verify B={b}: {matched}/{b} sequences identical to running alone ({} tokens each){}",
                steps + 1,
                if exact_expected { "" } else { " [tensor-core GEMM path: near-tie flips allowed]" }
            );
        }
        drop(sess);
        drop(model);
        drop(ctx);
        let issues = validation_issue_count();
        if issues > 0 || !all_ok {
            bail!("verify failed ({issues} validation issues)");
        }
        return Ok(());
    }

    // Warm-up (the GPU idles at low clocks while the model loads).
    run(&mut sess, max_b.min(4), 4)?;

    if profile {
        // Per-dispatch GPU time of batched decode steps: prefill B sequences, decode 16
        // steps (pools settle), then profile 4 steps.
        const STEPS: usize = 4;
        for &b in &npl {
            let (out, ..) = run(&mut sess, b, 16)?;
            let mut cur: Vec<u32> = out.iter().map(|o| *o.last().expect("tokens")).collect();
            let mut runs = Vec::new();
            for _ in 0..STEPS {
                let rows: Vec<(u32, u32)> = cur.iter().enumerate().map(|(s, &t)| (s as u32, t)).collect();
                runs.push(sess.profile_batch(&rows)?);
                cur = sess.last_tokens(rows.len());
            }
            print_profile(&format!("GPU profile, decode step at B={b}"), &runs, STEPS as f64);
        }
        return Ok(());
    }
    // Swaps: M13 expert swaps during the row's prefill + decode (count, ms; included in the
    // times).
    if !json {
        println!("|    PP |     TG |    B |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      swaps |");
        println!("|-------|--------|------|----------|----------|----------|----------|------------|");
    }
    for &b in &npl {
        let before = sess.res_stats;
        let (_, t_pp, t_tg) = run(&mut sess, b, ntg)?;
        let after = sess.res_stats;
        if json {
            let rec = serde_json::json!({
                "kind": "row", "b": b, "npp": npp, "ntg": ntg,
                "pp_tok_s": (b * npp) as f64 / t_pp,
                "tg_tok_s": (b * ntg) as f64 / t_tg,
                "swaps": after.swaps - before.swaps,
                "peak_vram_bytes": ctx.memory.peak(),
            });
            println!("{rec}");
            ctx.memory_check()?;
            continue;
        }
        println!(
            "| {npp:>5} | {ntg:>6} | {b:>4} | {t_pp:>8.3} | {:>8.1} | {t_tg:>8.3} | {:>8.1} | {:>5} {:>4.0}ms |",
            (b * npp) as f64 / t_pp,
            (b * ntg) as f64 / t_tg,
            after.swaps - before.swaps,
            after.swap_ms - before.swap_ms
        );
        ctx.memory_check()?;
    }
    drop(sess);
    drop(model);
    drop(ctx);
    let issues = validation_issue_count();
    if issues > 0 {
        bail!("{issues} validation issue(s)");
    }
    Ok(())
}

/// Aggregate per-dispatch timings by label over `runs`, per run (`per` runs).
fn print_profile(title: &str, runs: &[Vec<(String, f64)>], per: f64) {
    let mut agg: std::collections::HashMap<&str, (f64, usize)> = Default::default();
    let mut total = 0.0;
    for (label, ns) in runs.iter().flatten() {
        let e = agg.entry(label.as_str()).or_default();
        e.0 += ns;
        e.1 += 1;
        total += ns;
    }
    let mut rows: Vec<_> = agg.into_iter().collect();
    rows.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
    println!("{title} ({:.3} ms total, serialized by timestamps):", total / 1e6 / per);
    println!("  {:>8} {:>6} {:>7}  dispatch", "ms", "%", "count");
    for (label, (ns, n)) in rows.iter().take(25) {
        println!("  {:>8.3} {:>5.1}% {:>7}  {label}", ns / 1e6 / per, 100.0 * ns / total, *n as f64 / per);
    }
}
