//! MoE routing statistics for M13 residency decisions: how skewed is expert selection, and
//! how many cold-expert bytes would a batched decode step touch under layer-granular vs
//! expert-granular residency?
//!
//! Calibration: prefill `--ncal` prompts (windows of parity/prompt3.txt) and count expert
//! selections per (layer, expert). Evaluation: `--neval` other prompts are prefilled, then
//! decoded together for `--ntg` steps at batch B = neval; per step and layer, the set of
//! experts the B rows touch is recorded. A residency policy marks `cold` (layer, expert)
//! pairs; a step copies every touched cold expert once. Reported per step (mean):
//!   - layer:  cold = every expert of the `--streamed` layers spread evenly (ResidencyPlan)
//!   - expert: cold = the same number of experts, globally least selected in calibration
//!   - oracle: same, ranked by the evaluation's own counts (upper bound for a static set)
//!
//! `--cal-file` / `--eval-file` give the two prompt sets disjoint text (windows at stride npp);
//! the default for both is parity/prompt3.txt (overlapping windows: optimistic).
//!
//! Usage: vulkan-llm-route-stats --model M [--ncal 16] [--neval 16] [--npp 128] [--ntg 64]
//!        [--streamed 12] [--cal-file F] [--eval-file F]

use anyhow::{bail, Context, Result};

use vulkan_llm_gguf::tokenizer::Tokenizer;
use vulkan_llm_gguf::GgufFile;
use vulkan_llm_graph::{argmax, Model, ModelConfig, Session, SessionConfig};
use vulkan_llm_kernels::profile::KernelProfiles;
use vulkan_llm_runtime::DeviceContext;

const TEXT: &str = include_str!("../../../../parity/prompt3.txt");

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let (mut cal_file, mut eval_file): (Option<String>, Option<String>) = (None, None);
    let (mut model_path, mut ncal, mut neval, mut npp, mut ntg, mut streamed) = (None, 16usize, 16usize, 128usize, 64usize, 12usize);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--model" | "-m" => model_path = Some(val()?),
            "--ncal" => ncal = val()?.parse()?,
            "--neval" => neval = val()?.parse()?,
            "--npp" => npp = val()?.parse()?,
            "--ntg" => ntg = val()?.parse()?,
            "--streamed" => streamed = val()?.parse()?,
            "--cal-file" => cal_file = Some(val()?),
            "--eval-file" => eval_file = Some(val()?),
            other => bail!("unknown argument {other:?}"),
        }
    }
    let gguf = GgufFile::open(model_path.context("--model is required")?)?;
    let cfg = ModelConfig::from_gguf(&gguf)?;
    let (nl, ne, k) = (cfg.n_layer as usize, cfg.n_expert as usize, cfg.n_expert_used as usize);
    if ne == 0 {
        bail!("not an MoE model");
    }
    let tok = Tokenizer::from_gguf(&gguf)?;
    // A prompt set: from a file, disjoint windows (stride npp); else overlapping windows of
    // the built-in text (stride 17, like vulkan-llm-batched).
    let load = |f: &Option<String>| -> Result<(Vec<u32>, usize)> {
        Ok(match f {
            Some(p) => (tok.encode(&std::fs::read_to_string(p).with_context(|| format!("read {p}"))?, false), npp),
            None => (tok.encode(TEXT, false), 17),
        })
    };
    let (cal_toks, cal_stride) = load(&cal_file)?;
    let (eval_toks, eval_stride) = load(&eval_file)?;
    for (name, (t, st), n) in [("cal", (&cal_toks, cal_stride), ncal), ("eval", (&eval_toks, eval_stride), neval)] {
        if st == npp && t.len() < n * npp {
            eprintln!("warning: {name} text has {} tokens < {n} x {npp}: windows wrap around", t.len());
        }
    }
    let window = |t: &[u32], stride: usize, s: usize| -> Vec<u32> { (0..npp).map(|i| t[(s * stride + i) % t.len()]).collect() };
    let cal_prompt = |s: usize| window(&cal_toks, cal_stride, s);
    let eval_prompt = |s: usize| window(&eval_toks, eval_stride, s);

    let ctx = DeviceContext::bootstrap()?;
    let profiles = KernelProfiles::load_for(&ctx)?;
    let n_seq = (ncal + neval) as u32;
    let scfg = SessionConfig { ctx_len: (npp + ntg + 1) as u32, n_seq, max_batch: npp.max(neval) as u32, coopmat: true, kv_f16: true };
    let model = Model::load(&ctx, &gguf, Session::vram_estimate(&cfg, &scfg))?;
    let mut sess = Session::new(&ctx, &model, &profiles, scfg)?;
    sess.enable_capture()?;

    // Calibration counts.
    let mut cal = vec![vec![0u64; ne]; nl];
    for s in 0..ncal {
        sess.forward_seq(s as u32, &cal_prompt(s))?;
        for (li, row) in cal.iter_mut().enumerate() {
            for &e in sess.captured_ids(li) {
                row[e as usize] += 1;
            }
        }
    }
    // Evaluation: prefill, then batched decode; per step, per layer touched-expert sets.
    let mut cur = Vec::with_capacity(neval);
    for j in 0..neval {
        let s = (ncal + j) as u32;
        cur.push(argmax(&sess.forward_seq(s, &eval_prompt(j))?));
    }
    let mut ev = vec![vec![0u64; ne]; nl];
    let mut steps: Vec<Vec<Vec<bool>>> = Vec::with_capacity(ntg); // [step][layer][expert]
    for _ in 0..ntg {
        let rows: Vec<(u32, u32)> = cur.iter().enumerate().map(|(j, &t)| ((ncal + j) as u32, t)).collect();
        cur = sess.decode_batch(&rows)?;
        let mut touched = vec![vec![false; ne]; nl];
        for li in 0..nl {
            for &e in sess.captured_ids(li) {
                touched[li][e as usize] = true;
                ev[li][e as usize] += 1;
            }
        }
        steps.push(touched);
    }

    // Skew: share of selections landing on each layer's top-x experts (calibration).
    println!("model: {nl} layers x {ne} experts, top-{k}; cal {ncal}x{npp} tokens, eval B={neval} x {ntg} steps");
    for frac in [0.25, 0.5, 0.75] {
        let top = (ne as f64 * frac) as usize;
        let share: f64 = cal
            .iter()
            .map(|row| {
                let mut r = row.clone();
                r.sort_unstable_by(|a, b| b.cmp(a));
                r[..top].iter().sum::<u64>() as f64 / r.iter().sum::<u64>().max(1) as f64
            })
            .sum::<f64>()
            / nl as f64;
        println!("calibration: top {:>3}% of experts per layer take {:>5.1}% of selections (uniform: {:.0}%)", (frac * 100.0) as u32, share * 100.0, frac * 100.0);
    }

    // Policies (each a cold mask of `streamed * ne` experts).
    let n_cold = streamed * ne;
    let layer_mask = {
        let mut m = vec![vec![false; ne]; nl];
        for j in 0..streamed {
            m[((2 * j + 1) * nl) / (2 * streamed)].iter_mut().for_each(|b| *b = true);
        }
        m
    };
    let rank_mask = |counts: &Vec<Vec<u64>>| {
        let mut all: Vec<(u64, usize, usize)> = (0..nl).flat_map(|l| (0..ne).map(move |e| (l, e))).map(|(l, e)| (counts[l][e], l, e)).collect();
        all.sort_unstable();
        let mut m = vec![vec![false; ne]; nl];
        for &(_, l, e) in &all[..n_cold] {
            m[l][e] = true;
        }
        m
    };
    let per_step = |mask: &Vec<Vec<bool>>| -> f64 {
        let total: usize = steps.iter().map(|t| (0..nl).map(|l| (0..ne).filter(|&e| t[l][e] && mask[l][e]).count()).sum::<usize>()).sum();
        total as f64 / steps.len().max(1) as f64
    };
    let touched_all = per_step(&vec![vec![true; ne]; nl]);
    println!("eval: {:.0} of {} (layer, expert) pairs touched per step ({:.0}%)", touched_all, nl * ne, 100.0 * touched_all / (nl * ne) as f64);
    let cal_mask = rank_mask(&cal);
    for (name, mask) in [("layer (current)", &layer_mask), ("expert (calibrated)", &cal_mask), ("expert (oracle)", &rank_mask(&ev))] {
        let c = per_step(mask);
        println!("{name:>20}: {c:>6.0} cold experts copied per step of {n_cold} cold ({:.0}%)", 100.0 * c / n_cold as f64);
    }
    // Adaptive: start from the calibrated set; after each step, promote up to `p` missed
    // experts per layer-agnostic budget (highest decayed score) by demoting the resident
    // expert with the lowest score. Scores: calibration counts, then decayed step counts.
    // Per-layer even split (same resident count per layer): coldest by calibration, or
    // arbitrary (the highest expert ids: no calibration profile).
    let per_layer = n_cold / nl;
    let even_cal: Vec<Vec<bool>> = cal
        .iter()
        .map(|row| {
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by_key(|&e| row[e]);
            let mut m = vec![false; ne];
            idx[..per_layer].iter().for_each(|&e| m[e] = true);
            m
        })
        .collect();
    let even_blind: Vec<Vec<bool>> = (0..nl).map(|_| (0..ne).map(|e| e >= ne - per_layer).collect()).collect();
    println!("{:>20}: {:>6.0} cold experts copied per step", "even (calibrated)", per_step(&even_cal));
    for (start_name, start, use_cal) in [("global cal", &cal_mask, true), ("even cal", &even_cal, true), ("even blind", &even_blind, false)] {
    for p in [8usize, 32, 128] {
        let mut cold = start.clone();
        let mut score: Vec<Vec<f64>> = cal.iter().map(|r| r.iter().map(|&c| if use_cal { c as f64 / ncal.max(1) as f64 } else { 0.0 }).collect()).collect();
        let (mut misses, mut promos) = (0usize, 0usize);
        for t in &steps {
            let mut missed: Vec<(usize, usize)> = Vec::new();
            for l in 0..nl {
                for e in 0..ne {
                    score[l][e] *= 0.9;
                    if t[l][e] {
                        score[l][e] += 1.0;
                        if cold[l][e] {
                            missed.push((l, e));
                        }
                    }
                }
            }
            misses += missed.len();
            missed.sort_by(|a, b| score[b.0][b.1].total_cmp(&score[a.0][a.1]));
            for &(l, e) in missed.iter().take(p) {
                // Demote the least-scored resident expert of the same layer (same tensor sizes).
                let victim = (0..ne).filter(|&v| !cold[l][v]).min_by(|&a, &b| score[l][a].total_cmp(&score[l][b]));
                if let Some(v) = victim.filter(|&v| score[l][v] < score[l][e]) {
                    cold[l][v] = true;
                    cold[l][e] = false;
                    promos += 1;
                }
            }
        }
        let n = steps.len().max(1) as f64;
        println!("{:>20}: {:>6.0} cold experts copied per step, {:.0} promotions per step", format!("{start_name} p={p}"), misses as f64 / n, promos as f64 / n);
    }
    }
    Ok(())
}
