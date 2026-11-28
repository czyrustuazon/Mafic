//! M4a autotune CLI.
//!
//! `vulkan-llm-tune [--kernel gemv|gemm|gemv_q|all] [--grid small|full] [--wtype f16|f32|all]
//!   [--m 512] [--shapes <substring>] [--skip-lm-head] [--warmup N] [--runs N]
//!   [--out <path>] [--dry-run]`
//!
//! Sweeps the Qwen3-30B-A3B weight shapes and writes the winners to
//! `profiles/autotune/<device-slug>.json` (rows for other keys are kept).

use anyhow::{bail, Context, Result};
use std::path::PathBuf;
use std::time::Instant;

use vulkan_llm_kernels::shapes::{PREFILL_M, QUANT_GEMV_SHAPES, QWEN3_30B_A3B};
use vulkan_llm_kernels::{Timing, WeightType};
use vulkan_llm_runtime::{validation_issue_count, DeviceContext, Submitter};
use vulkan_llm_tune::db::{DeviceInfo, ProfileDb};
use vulkan_llm_tune::grid::{gemm_grid, gemv_grid, Grid, Limits};
use vulkan_llm_tune::{tune_gemm, tune_gemv, tune_gemv_q, Outcome, SweepSettings};

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut kernels = vec!["gemv", "gemm"];
    let mut grid = Grid::Small;
    let mut wtypes = vec![WeightType::F16, WeightType::F32];
    let mut m = PREFILL_M;
    let mut shape_filter: Option<String> = None;
    let mut skip_lm_head = false;
    let mut timing = Timing::default();
    let mut out: Option<PathBuf> = None;
    let mut dry_run = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--kernel" => {
                kernels = match value()?.as_str() {
                    "gemv" => vec!["gemv"],
                    "gemm" => vec!["gemm"],
                    "gemv_q" => vec!["gemv_q"],
                    "all" => vec!["gemv", "gemm", "gemv_q"],
                    other => bail!("unknown kernel {other:?}"),
                }
            }
            "--grid" => {
                let v = value()?;
                grid = Grid::parse(&v).with_context(|| format!("unknown grid {v:?} (small|full)"))?;
            }
            "--wtype" => {
                wtypes = match value()?.as_str() {
                    "f16" => vec![WeightType::F16],
                    "f32" => vec![WeightType::F32],
                    "all" => vec![WeightType::F16, WeightType::F32],
                    other => bail!("unknown weight type {other:?}"),
                }
            }
            "--m" => m = value()?.parse()?,
            "--shapes" => shape_filter = Some(value()?),
            "--skip-lm-head" => skip_lm_head = true,
            "--warmup" => timing.warmup = value()?.parse()?,
            "--runs" => timing.runs = value()?.parse()?,
            "--out" => out = Some(PathBuf::from(value()?)),
            "--dry-run" => dry_run = true,
            "-h" | "--help" => {
                println!(
                    "usage: vulkan-llm-tune [--kernel gemv|gemm|gemv_q|all] [--grid small|full] \
                     [--wtype f16|f32|all] [--m M] [--shapes <substr>] [--skip-lm-head] \
                     [--warmup N] [--runs N] [--out <path>] [--dry-run]"
                );
                return Ok(());
            }
            other => bail!("unknown argument {other:?}"),
        }
    }

    let ctx = DeviceContext::bootstrap()?;
    let limits = Limits {
        max_invocations: ctx.properties.limits.max_compute_work_group_invocations,
        max_shared_bytes: ctx.properties.limits.max_compute_shared_memory_size,
    };
    let gemv_configs = gemv_grid(grid, limits);
    let gemm_configs = gemm_grid(grid, limits);
    let device = DeviceInfo {
        name: ctx.device_name().to_string_lossy().into_owned(),
        slug: ctx.slug(),
        fingerprint: ctx.fingerprint(),
    };
    let path = out.unwrap_or_else(|| {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest.parent().and_then(|p| p.parent()).unwrap_or(&manifest).to_path_buf();
        root.join("profiles/autotune").join(format!("{}.json", device.slug))
    });

    let shapes: Vec<_> = QWEN3_30B_A3B
        .iter()
        .filter(|s| shape_filter.as_ref().map_or(true, |f| s.name.contains(f.as_str())))
        .filter(|s| !(skip_lm_head && s.n > 100_000))
        .collect();

    println!("vulkan-llm M4a autotune");
    println!("  device:  {} ({})", device.name, device.fingerprint);
    println!(
        "  grid:    {} (gemv {} configs, gemm {} configs), warm-up {}, timed {}",
        grid.label(),
        gemv_configs.len(),
        gemm_configs.len(),
        timing.warmup,
        timing.runs
    );
    println!("  out:     {}", path.display());
    if dry_run {
        for s in &shapes {
            println!("  shape:   {:<22} N={:<7} K={}", s.name, s.n, s.k);
        }
        return Ok(());
    }

    let mut db = ProfileDb::load_or_new(&path, device)?;
    let submitter = Submitter::new(&ctx)?;
    let started = Instant::now();
    println!(
        "  {:<4} {:<3} {:<22} {:>5} {:>7} {:>5}  {:>11} {:>11} {:>7}  {:<16} {:>6}",
        "kern", "w", "tensor", "M", "N", "K", "default µs", "best µs", "speedup", "best config", "failed"
    );
    if kernels.contains(&"gemv_q") {
        for &(name, q, n, k) in QUANT_GEMV_SHAPES {
            if shape_filter.as_ref().is_some_and(|f| !name.contains(f.as_str()))
                || (skip_lm_head && n > 100_000)
            {
                continue;
            }
            let settings = SweepSettings { grid, timing };
            let t0 = Instant::now();
            let outcome = tune_gemv_q(&ctx, &submitter, name, q, n, k, &gemv_configs, settings)?;
            let e = &outcome.entry;
            println!(
                "  {:<6} {:<3} {:<22} {:>5} {:>7} {:>5}  {:>11.1} {:>11.1} {:>6.2}x  {:<16} {:>6}  ({:.0}s; {:.0} GB/s)",
                "gemv_q",
                q.label(),
                name,
                1,
                n,
                k,
                outcome.default.median_ns / 1e3,
                outcome.best.median_ns / 1e3,
                e.speedup_vs_default,
                outcome.best.config,
                e.configs_failed,
                t0.elapsed().as_secs_f64(),
                outcome.best.gbps()
            );
            db.upsert(outcome.entry);
            db.save(&path)?;
        }
    }
    for &kernel in kernels.iter().filter(|k| **k != "gemv_q") {
        for &wtype in &wtypes {
            for shape in &shapes {
                let settings = SweepSettings { grid, timing };
                let t0 = Instant::now();
                let outcome: Outcome = match kernel {
                    "gemv" => tune_gemv(&ctx, &submitter, shape, wtype, &gemv_configs, settings)?,
                    // Prefill only applies lm_head to the last token.
                    _ if shape.n > 100_000 => continue,
                    _ => tune_gemm(&ctx, &submitter, m, shape, wtype, &gemm_configs, settings)?,
                };
                let e = &outcome.entry;
                println!(
                    "  {:<4} {:<3} {:<22} {:>5} {:>7} {:>5}  {:>11.1} {:>11.1} {:>6.2}x  {:<16} {:>6}  ({:.0}s; {})",
                    kernel,
                    wtype.label(),
                    shape.name,
                    e.shape.m,
                    e.shape.n,
                    e.shape.k,
                    outcome.default.median_ns / 1e3,
                    outcome.best.median_ns / 1e3,
                    e.speedup_vs_default,
                    outcome.best.config,
                    e.configs_failed,
                    t0.elapsed().as_secs_f64(),
                    if kernel == "gemv" {
                        format!("{:.0} GB/s", outcome.best.gbps())
                    } else {
                        format!("{:.1} TFLOP/s", outcome.best.tflops())
                    }
                );
                db.upsert(outcome.entry);
                // Save as we go: a long sweep that dies late keeps its finished rows.
                db.save(&path)?;
            }
        }
    }
    println!(
        "  done:    {} rows in {} ({:.0}s)",
        db.entries.len(),
        path.display(),
        started.elapsed().as_secs_f64()
    );
    drop(submitter);
    drop(ctx);
    let issues = validation_issue_count();
    if issues > 0 {
        bail!("{issues} validation warning(s)/error(s); see log above");
    }
    Ok(())
}
