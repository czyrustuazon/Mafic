//! M9 parity: compare our GPU forward against (a) the f64 CPU reference
//! ([`vulkan_llm_graph::reference`]) and (b) llama.cpp's greedy continuation + top-k logprobs.
//!
//! The llama.cpp side comes from `llama-server` `/completion` with the prompt given as our
//! token ids (`--emit-ids` prints them), `temperature: 0`, `n_probs: 10`. Comparisons are
//! **teacher-forced** on llama.cpp's tokens, so one near-tie flip does not cascade.
//!
//! Usage:
//!   vulkan-llm-parity --model M (--prompt P [--chat] | --prompt-file F) --emit-ids
//!   vulkan-llm-parity --model M (--prompt P [--chat]) [--llama cuda.json [--floor cpu_tf.json]] [--cpu] [--gen N]
//!   vulkan-llm-parity --model M ... --tf-prompts cuda.json   # per-step prompts for parity/llama_tf.sh
//!   vulkan-llm-parity --compare a.json b.json                 # llama.cpp backend vs backend

use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeSet;

use vulkan_llm_gguf::tokenizer::Tokenizer;
use vulkan_llm_gguf::GgufFile;
use vulkan_llm_graph::{argmax, reference, Model, Session, SessionConfig};
use vulkan_llm_kernels::profile::KernelProfiles;
use vulkan_llm_runtime::{validation_issue_count, DeviceContext};

/// llama.cpp per-step output: chosen token and its top-k (id, logprob).
struct LlamaStep {
    id: u32,
    top: Vec<(u32, f64)>,
}

fn load_llama(path: &str) -> Result<Vec<LlamaStep>> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let probs = v["completion_probabilities"].as_array().context("no completion_probabilities")?;
    probs
        .iter()
        .map(|p| {
            let id = p["id"].as_u64().context("id")? as u32;
            let top = p["top_logprobs"]
                .as_array()
                .context("top_logprobs")?
                .iter()
                .map(|t| Ok((t["id"].as_u64().context("id")? as u32, t["logprob"].as_f64().context("logprob")?)))
                .collect::<Result<Vec<_>>>()?;
            Ok(LlamaStep { id, top })
        })
        .collect()
}

/// Tokens llama.cpp gives less probability than this (log-prob, ~1/22000) are ignored: a
/// large relative error on a 1e-9 probability is numerical noise, not a divergence.
const MIN_LP: f64 = -10.0;

/// A top-1 flip vs llama.cpp is accepted when both sides rank the two tokens within this
/// many nats (llama.cpp CUDA vs its own CPU backend moves mid-probability tokens by ~0.5–2).
const TIE: f64 = 0.5;

/// Gate vs the llama.cpp floor (CUDA vs CPU, same tokens). An exact implementation is
/// expected near 1x (it inherits only llama.cpp CUDA's own quantization error); measured
/// 0.44–1.12x on the 6 M9 runs. A real semantic bug shows up as several nats and many flips.
const FLOOR_MEAN: f64 = 1.25;
const FLOOR_MAX: f64 = 1.5;

/// GPU-vs-CPU-reference gates when prefill GEMMs run on tensor cores (f16 inputs, f32
/// accumulate): per-layer hidden rel-L2 and the router-probability gap at which an expert-set
/// difference counts as a near-tie (2026-11-28, 30B: hidden ≤ 1.4e-2, gaps ≤ 3e-3). Logits are
/// gated against llama.cpp CUDA's own distance from the reference; F16_MAX_DLP (top-10
/// |Δlogprob|) applies only without llama.cpp data.
const F16_MAX_HIDDEN: f64 = 5e-2;
const F16_EXPERT_GAP: f64 = 5e-3;
const F16_MAX_DLP: f64 = 2.0;

/// "max X, mean Y, p90 Z" of per-step max |Δlogprob|.
fn stats(v: &[f64]) -> String {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let mean = s.iter().sum::<f64>() / s.len().max(1) as f64;
    let p90 = s.get((s.len() * 9 / 10).min(s.len().saturating_sub(1))).copied().unwrap_or(0.0);
    format!("per-step max |Δlogprob|: max {:.4}, mean {mean:.4}, p90 {p90:.4}", s.last().copied().unwrap_or(0.0))
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn max(v: &[f64]) -> f64 {
    v.iter().cloned().fold(0.0, f64::max)
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = l.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m;
    l.iter().map(|&v| v as f64 - z).collect()
}

/// Logit gap between the best and second-best token.
fn margin(l: &[f32]) -> f64 {
    let a = argmax(l) as usize;
    let b = l.iter().enumerate().filter(|&(i, _)| i != a).map(|(_, &v)| v).fold(f32::NEG_INFINITY, f32::max);
    (l[a] - b) as f64
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).abs()).fold(0.0, f64::max)
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        num += (g as f64 - w as f64).powi(2);
        den += (w as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let mut model_path = None;
    let mut prompt = String::from("The capital of France is");
    let (mut chat, mut emit, mut cpu) = (false, false, false);
    let mut coopmat = true;
    let mut vram_budget: Option<u64> = None;
    let mut llama_path = None;
    let mut n_gen = 64usize;
    let mut tf_prompts: Option<String> = None;
    let mut compare: Option<(String, String)> = None;
    let mut floor_path: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--model" | "-m" => model_path = Some(val()?),
            "--prompt" | "-p" => prompt = val()?,
            "--prompt-file" => prompt = std::fs::read_to_string(val()?)?,
            "--chat" => chat = true,
            "--emit-ids" => emit = true,
            "--cpu" => cpu = true,
            "--no-coopmat" => coopmat = false,
            "--vram-budget" => vram_budget = Some(vulkan_llm_runtime::parse_size(&val()?)?),
            "--llama" => llama_path = Some(val()?),
            "--gen" | "-n" => n_gen = val()?.parse()?,
            "--tf-prompts" => tf_prompts = Some(val()?),
            "--compare" => compare = Some((val()?, val()?)),
            "--floor" => floor_path = Some(val()?),
            other => bail!("unknown argument {other:?}"),
        }
    }
    // llama.cpp backend vs backend (e.g. CUDA vs CPU), both teacher-forced on the same
    // sequence: the noise floor our tolerance is judged against.
    if let Some((a, b)) = compare {
        let (a, b) = (load_llama(&a)?, load_llama(&b)?);
        let (mut agree, mut per_step) = (0usize, Vec::new());
        for (sa, sb) in a.iter().zip(&b) {
            agree += (sa.top[0].0 == sb.top[0].0) as usize;
            let d = sa
                .top
                .iter()
                .filter(|t| t.1 > MIN_LP)
                .filter_map(|&(id, l)| sb.top.iter().find(|t| t.0 == id).map(|t| (t.1 - l).abs()))
                .fold(0.0, f64::max);
            per_step.push(d);
        }
        println!("llama vs llama: top-1 agree {agree}/{}, {}", a.len().min(b.len()), stats(&per_step));
        return Ok(());
    }
    let gguf = GgufFile::open(model_path.context("--model is required")?)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let text = if chat {
        let thinks = gguf
            .get("tokenizer.chat_template")
            .and_then(vulkan_llm_gguf::Value::as_str)
            .is_some_and(|t| t.contains("<think>"));
        let think = if thinks { "<think>\n\n</think>\n\n" } else { "" };
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{think}")
    } else {
        prompt
    };
    let ids = tok.encode(&text, true);
    if emit {
        println!("{}", serde_json::to_string(&ids)?);
        return Ok(());
    }
    // One teacher-forced prompt per llama.cpp step (prompt + its first i tokens), for
    // querying another llama.cpp backend step by step.
    if let Some(path) = tf_prompts {
        let steps = load_llama(&path)?;
        let mut seq = ids.clone();
        for s in &steps {
            println!("{}", serde_json::to_string(&seq)?);
            seq.push(s.id);
        }
        return Ok(());
    }
    let p = ids.len();

    let ctx = DeviceContext::bootstrap()?;
    if let Some(b) = vram_budget {
        ctx.memory.set_budget(b)?;
    }
    let profiles = KernelProfiles::load_for(&ctx)?;
    // --no-coopmat is the exact FP32 path: f32 KV cache too.
    let scfg = SessionConfig { ctx_len: 2048, n_seq: 1, max_batch: 512, coopmat, kv_f16: coopmat };
    let model = Model::load(&ctx, &gguf, Session::vram_estimate(&vulkan_llm_graph::ModelConfig::from_gguf(&gguf)?, &scfg))?;
    let c = model.cfg.clone();
    let mut sess = Session::new(&ctx, &model, &profiles, scfg)?;
    println!("model {:?}, prompt {p} tokens; {}", c.arch, ctx.memory_report());
    if model.plan.cold > 0 {
        println!("residency: {} of {} experts per layer cold", model.plan.cold, model.cfg.n_expert);
    }

    // --- our free-running greedy continuation ---
    let mut ours = Vec::new();
    // (decode_greedy: the cached command buffer + GPU argmax path)
    let mut t = argmax(&sess.forward(&ids)?);
    for _ in 0..n_gen {
        ours.push(t);
        if tok.is_eog(t) {
            break;
        }
        t = sess.decode_greedy(t)?;
    }

    // Continuation to teacher-force: llama.cpp's when given, else ours.
    let llama = llama_path.as_deref().map(load_llama).transpose()?;
    let cont: Vec<u32> = match &llama {
        Some(s) => s.iter().map(|s| s.id).collect(),
        None => ours.clone(),
    };
    let n = cont.len();
    ensure!(n > 0, "empty continuation");

    // --- GPU: prefill with capture, then teacher-forced decode collecting logits ---
    sess.reset();
    sess.enable_capture()?;
    let mut gpu_logits = vec![sess.forward(&ids)?];
    let gpu_hidden: Vec<Vec<f32>> = (0..c.n_layer as usize).map(|li| sess.captured_hidden(li).to_vec()).collect();
    let gpu_ids: Vec<Vec<u32>> = if c.n_expert > 0 {
        (0..c.n_layer as usize).map(|li| sess.captured_ids(li).to_vec()).collect()
    } else {
        vec![]
    };
    for &t in &cont[..n - 1] {
        gpu_logits.push(sess.forward(&[t])?);
    }

    let mut pass = true;

    // --- llama.cpp comparison ---
    if let Some(steps) = &llama {
        let first_div = ours.iter().zip(&cont).position(|(a, b)| a != b);
        println!(
            "free-running greedy vs llama.cpp: {}",
            match first_div {
                None => format!("identical for {} tokens", ours.len().min(n)),
                Some(i) => format!("first divergence at step {i} (ours {} vs llama {})", ours[i], cont[i]),
            }
        );
        let (mut agree, mut worst_lp, mut bad, mut per_step) = (0usize, 0f64, 0usize, Vec::new());
        let mut worst_desc = String::new();
        for (i, (s, gl)) in steps.iter().zip(&gpu_logits).enumerate() {
            let lp = log_softmax(gl);
            let d = s.top.iter().filter(|t| t.1 > MIN_LP).map(|&(id, l)| (lp[id as usize] - l).abs()).fold(0.0, f64::max);
            if d > worst_lp {
                let &(wid, wl) = s.top.iter().filter(|t| t.1 > MIN_LP).max_by(|a, b| {
                    (lp[a.0 as usize] - a.1).abs().total_cmp(&(lp[b.0 as usize] - b.1).abs())
                }).unwrap();
                worst_desc = format!(
                    "step {i}: {:?} ours {:.3} vs llama {wl:.3} (llama top-1 {:?} {:.3})",
                    tok.decode(&[wid], true),
                    lp[wid as usize],
                    tok.decode(&[s.top[0].0], true),
                    s.top[0].1
                );
            }
            worst_lp = worst_lp.max(d);
            per_step.push(d);
            let ours_top = argmax(gl);
            if ours_top == s.id {
                agree += 1;
            } else {
                // Acceptable only as a near-tie in both: our gap between the two tokens and
                // llama.cpp's (when its top-k includes our pick).
                let our_gap = lp[ours_top as usize] - lp[s.id as usize];
                let llama_gap = s
                    .top
                    .iter()
                    .find(|t| t.0 == ours_top)
                    .map(|t| s.top[0].1 - t.1)
                    .unwrap_or(f64::INFINITY);
                let near = our_gap < TIE && llama_gap < TIE;
                if !near {
                    bad += 1;
                }
                println!(
                    "  step {i:>3}: top-1 differs: ours {:?} vs llama {:?} (our gap {our_gap:.3}, llama gap {llama_gap:.3}) {}",
                    tok.decode(&[ours_top], true),
                    tok.decode(&[s.id], true),
                    if near { "near-tie" } else { "NOT A TIE" }
                );
            }
        }
        println!(
            "teacher-forced vs llama.cpp (llama top-{}): top-1 agree {agree}/{n}, {}",
            steps[0].top.len(),
            stats(&per_step)
        );
        println!("  worst: {worst_desc}");
        if bad > 0 {
            pass = false;
        }
        // Tolerance = llama.cpp's own backend spread: its CUDA (--llama) vs another
        // llama.cpp backend teacher-forced on the same tokens (--floor, e.g. CPU -ngl 0).
        // We must be no further from llama.cpp CUDA than llama.cpp CPU is.
        if let Some(fp) = &floor_path {
            let fl = load_llama(fp)?;
            ensure!(fl.len() >= n, "floor file has {} steps, need {n}", fl.len());
            let floor: Vec<f64> = steps
                .iter()
                .zip(&fl)
                .map(|(a, b)| {
                    a.top
                        .iter()
                        .filter(|t| t.1 > MIN_LP)
                        .filter_map(|&(id, l)| b.top.iter().find(|t| t.0 == id).map(|t| (t.1 - l).abs()))
                        .fold(0.0, f64::max)
                })
                .collect();
            let floor_agree = steps.iter().zip(&fl).filter(|(a, b)| a.id == b.top[0].0).count();
            println!("floor (llama.cpp CUDA vs {fp}): top-1 agree {floor_agree}/{n}, {}", stats(&floor));
            let (om, fm) = (mean(&per_step), mean(&floor));
            let ok = om <= FLOOR_MEAN * fm && worst_lp <= FLOOR_MAX * max(&floor);
            println!("  ours/floor: mean {:.2}x, max {:.2}x -> {}", om / fm, worst_lp / max(&floor), if ok { "within tolerance" } else { "ABOVE TOLERANCE" });
            if !ok {
                pass = false;
            }
        } else if worst_lp > 1.0 {
            println!("  max |Δlogprob| {worst_lp:.3} > 1.0 (no --floor given)");
            pass = false;
        }
    } else {
        println!("our greedy ({} tokens): {:?}", ours.len(), tok.decode(&ours, false));
    }

    // --- CPU reference comparison ---
    if cpu {
        let seq: Vec<u32> = ids.iter().chain(&cont[..n - 1]).copied().collect();
        let at: Vec<usize> = (p - 1..seq.len()).collect();
        let t0 = std::time::Instant::now();
        let r = reference::forward(&gguf, &c, &seq, &at)?;
        // Exact gates for the FP32 path; the tensor-core prefill rounds GEMM inputs to f16.
        let exact = !sess.uses_coopmat();
        println!("reference gates: {}", if exact { "exact (FP32 path)" } else { "f16 tensor-core prefill (use --no-coopmat for exact)" });
        println!("cpu reference: {} tokens in {:.1}s", seq.len(), t0.elapsed().as_secs_f64());
        let d = c.dim as usize;
        let mut worst_layer = (0usize, 0f64);
        for (li, gh) in gpu_hidden.iter().enumerate() {
            let e = rel_l2(gh, &r.hidden[li][..p * d]);
            if e > worst_layer.1 {
                worst_layer = (li, e);
            }
        }
        println!(
            "prefill hidden (GPU vs CPU, rel L2): last layer {:.2e}, worst layer {} {:.2e}",
            rel_l2(&gpu_hidden[gpu_hidden.len() - 1], &r.hidden[gpu_hidden.len() - 1][..p * d]),
            worst_layer.0,
            worst_layer.1
        );
        if worst_layer.1 > if exact { 1e-3 } else { F16_MAX_HIDDEN } {
            pass = false;
        }
        if c.n_expert > 0 {
            let k = c.n_expert_used as usize;
            let ne = c.n_expert as usize;
            let (mut same, mut total, mut ties) = (0usize, 0usize, 0usize);
            for li in 0..c.n_layer as usize {
                for t in 0..p {
                    let g: BTreeSet<u32> = gpu_ids[li][t * k..(t + 1) * k].iter().copied().collect();
                    let w: BTreeSet<u32> = r.expert_ids[li][t * k..(t + 1) * k].iter().copied().collect();
                    total += 1;
                    if g == w {
                        same += 1;
                    } else {
                        // Differences must sit at the k-th/(k+1)-th boundary with a tiny gap.
                        let pr = &r.router_probs[li][t * ne..(t + 1) * ne];
                        let mut s: Vec<f32> = pr.to_vec();
                        s.sort_by(|a, b| b.total_cmp(a));
                        let gap = (s[k - 1] - s[k]) as f64;
                        if gap < if exact { 1e-4 } else { F16_EXPERT_GAP } {
                            ties += 1;
                        } else {
                            pass = false;
                        }
                        println!("  layer {li} token {t}: expert set differs (boundary prob gap {gap:.2e})");
                    }
                }
            }
            println!("expert selection (GPU vs CPU): {same}/{total} (layer, token) sets identical, {ties} at near-ties");
        }
        let (mut worst, mut flips) = (0f64, 0usize);
        for (i, (gl, cl)) in gpu_logits.iter().zip(&r.logits).enumerate() {
            let dd = max_abs_diff(gl, cl);
            worst = worst.max(dd);
            if argmax(gl) != argmax(cl) {
                let m = margin(cl);
                println!("  step {i}: GPU/CPU argmax differ (CPU margin {m:.4}, max |Δ| {dd:.4})");
                if m > 2.0 * dd {
                    pass = false;
                }
                flips += 1;
            }
        }
        // Same metric as vs llama.cpp: per step, max |Δlogprob| over the reference's top-10
        // tokens with log-prob > MIN_LP.
        let lp_steps: Vec<f64> = gpu_logits
            .iter()
            .zip(&r.logits)
            .map(|(gl, cl)| {
                let (lg, lc) = (log_softmax(gl), log_softmax(cl));
                let mut order: Vec<usize> = (0..lc.len()).collect();
                order.sort_by(|&a, &b| lc[b].total_cmp(&lc[a]));
                order[..10].iter().filter(|&&i| lc[i] > MIN_LP).map(|&i| (lg[i] - lc[i]).abs()).fold(0.0, f64::max)
            })
            .collect();
        println!(
            "logits (GPU vs CPU) over {n} steps: max |Δlogit| {worst:.4}, argmax flips {flips}; top-10 {}",
            stats(&lp_steps)
        );
        if let Some((i, _)) = lp_steps.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) {
            let (lg, lc) = (log_softmax(&gpu_logits[i]), log_softmax(&r.logits[i]));
            let mut order: Vec<usize> = (0..lc.len()).collect();
            order.sort_by(|&a, &b| lc[b].total_cmp(&lc[a]));
            let w = *order[..10]
                .iter()
                .filter(|&&j| lc[j] > MIN_LP)
                .max_by(|&&a, &&b| (lg[a] - lc[a]).abs().total_cmp(&(lg[b] - lc[b]).abs()))
                .unwrap();
            println!(
                "  worst: step {i}: {:?} GPU {:.3} vs CPU {:.3} (CPU top-1 {:?} {:.3})",
                tok.decode(&[w as u32], true),
                lg[w],
                lc[w],
                tok.decode(&[order[0] as u32], true),
                lc[order[0]]
            );
        }
        if exact && worst > 0.1 {
            pass = false;
        }
        // llama.cpp CUDA's own distance from the exact reference (same metric, its top-10).
        let llama_steps: Option<Vec<f64>> = llama.as_ref().map(|steps| {
            let mut agree = 0;
            let per: Vec<f64> = steps
                .iter()
                .zip(&r.logits)
                .map(|(s, cl)| {
                    let lp = log_softmax(cl);
                    agree += (argmax(cl) == s.id) as usize;
                    s.top.iter().filter(|t| t.1 > MIN_LP).map(|&(id, l)| (lp[id as usize] - l).abs()).fold(0.0, f64::max)
                })
                .collect();
            println!("CPU reference vs llama.cpp: top-1 agree {agree}/{n}, {}", stats(&per));
            per
        });
        if !exact {
            // Tensor-core prefill (f16 GEMM inputs): no further from the exact reference than
            // llama.cpp CUDA (Q8 activations) is on average, worst step within 2× of its worst.
            // Without llama.cpp data, a fixed bound.
            let ok = match &llama_steps {
                Some(ls) => mean(&lp_steps) <= mean(ls) && max(&lp_steps) <= 2.0 * max(ls),
                None => max(&lp_steps) <= F16_MAX_DLP,
            };
            println!(
                "  tensor-core path vs exact reference: {}",
                if ok { "within llama.cpp's own deviation" } else { "ABOVE TOLERANCE" }
            );
            if !ok {
                pass = false;
            }
        }
    }

    drop(sess);
    drop(model);
    drop(ctx);
    let issues = validation_issue_count();
    ensure!(issues == 0, "{issues} validation issue(s)");
    println!("{}", if pass { "PARITY PASS" } else { "PARITY FAIL" });
    if !pass {
        std::process::exit(1);
    }
    Ok(())
}
