//! M4: GEMV + GEMM over the Qwen3-30B-A3B weight shapes, checked against the CPU and timed
//! with GPU timestamps.
//!
//! Usage: `vulkan-llm-matmul [--kernel gemv|gemm|all] [--wtype f32|f16|all] [--runs K]
//!         [--m M] [--wg N] [--rows R] [--tile BM,BN,BK,TM,TN] [--skip-lm-head]`

use anyhow::{bail, Context, Result};
use vulkan_llm_kernels::shapes::{PREFILL_M, QWEN3_30B_A3B};
use vulkan_llm_kernels::profile::KernelProfiles;
use vulkan_llm_kernels::{run_gemm, run_gemv, Check, GemmConfig, GemvConfig, MatmulRun, WeightType};
use vulkan_llm_runtime::{validation_issue_count, DeviceContext};

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut kernels = vec!["gemv", "gemm"];
    let mut wtypes = vec![WeightType::F16, WeightType::F32];
    let mut runs = 20usize;
    let mut m = PREFILL_M;
    let mut gemv = GemvConfig::default();
    let mut gemm = GemmConfig::default();
    let mut skip_lm_head = false;
    let mut tuned = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--kernel" => {
                kernels = match value()?.as_str() {
                    "gemv" => vec!["gemv"],
                    "gemm" => vec!["gemm"],
                    "all" => vec!["gemv", "gemm"],
                    other => bail!("unknown kernel {other:?}"),
                }
            }
            "--wtype" => {
                wtypes = match value()?.as_str() {
                    "f16" => vec![WeightType::F16],
                    "f32" => vec![WeightType::F32],
                    "all" => vec![WeightType::F16, WeightType::F32],
                    other => bail!("unknown weight type {other:?}"),
                }
            }
            "--runs" => runs = value()?.parse()?,
            "--m" => m = value()?.parse()?,
            "--wg" => gemv.wg_size = value()?.parse()?,
            "--rows" => gemv.rows = value()?.parse()?,
            "--tile" => {
                let v: Vec<u32> = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()
                    .context("--tile wants BM,BN,BK,TM,TN")?;
                let [bm, bn, bk, tm, tn] = v[..] else {
                    bail!("--tile wants 5 values: BM,BN,BK,TM,TN");
                };
                gemm = GemmConfig { bm, bn, bk, tm, tn };
            }
            "--skip-lm-head" => skip_lm_head = true,
            "--tuned" => tuned = true,
            "-h" | "--help" => {
                println!(
                    "usage: vulkan-llm-matmul [--kernel gemv|gemm|all] [--wtype f32|f16|all] \
                     [--runs K] [--m M] [--wg N] [--rows R] [--tile BM,BN,BK,TM,TN] [--skip-lm-head] \
                     [--tuned (per-shape configs from profiles/autotune; overrides --wg/--rows/--tile)]"
                );
                return Ok(());
            }
            other => bail!("unknown argument {other:?}"),
        }
    }

    let ctx = DeviceContext::bootstrap()?;
    let device = ctx.device_name().to_string_lossy().into_owned();
    let validation = ctx.validation_enabled();
    let profiles = if tuned { KernelProfiles::load_for(&ctx)? } else { KernelProfiles::empty() };
    if tuned {
        println!(
            "  profile: {} ({} usable rows, {} stale)",
            profiles
                .path
                .as_ref()
                .map_or("none (defaults)".into(), |p| p.display().to_string()),
            profiles.len(),
            profiles.stale
        );
    }

    println!("vulkan-llm M4 matmul — Qwen3-30B-A3B shapes");
    println!("  device: {device}");
    println!(
        "  {:<4} {:<3} {:<22} {:>5} {:>7} {:>5} {:<14} {:>10} {:>9} {:>8} {:>6}",
        "kern", "w", "tensor", "M", "N", "K", "config", "median µs", "GB/s", "TFLOP/s", "err"
    );
    let mut results: Vec<MatmulRun> = Vec::new();
    for &kernel in &kernels {
        for &wtype in &wtypes {
            for shape in QWEN3_30B_A3B {
                let lm_head = shape.n > 100_000;
                if lm_head && skip_lm_head {
                    continue;
                }
                let mut source = String::new();
                let r = match kernel {
                    "gemv" => {
                        let cfg = if tuned {
                            let s = profiles.gemv(wtype, shape.n, shape.k);
                            source = format!("  [{:?}]", s.source);
                            s.config
                        } else {
                            gemv
                        };
                        run_gemv(&ctx, shape.n, shape.k, wtype, cfg, runs)?
                    }
                    // Prefill only computes lm_head for the last token; skip it in GEMM.
                    _ if lm_head => continue,
                    _ => {
                        let cfg = if tuned {
                            let s = profiles.gemm(wtype, m, shape.n, shape.k);
                            source = format!("  [{:?}]", s.source);
                            s.config
                        } else {
                            gemm
                        };
                        run_gemm(&ctx, m, shape.n, shape.k, wtype, cfg, runs, Check::SampledRows(48))?
                    }
                };
                println!(
                    "  {:<4} {:<3} {:<22} {:>5} {:>7} {:>5} {:<14} {:>10.1} {:>9.1} {:>8.2} {:>6.3}{}{}",
                    r.kernel,
                    r.wtype.label(),
                    shape.name,
                    r.m,
                    r.n,
                    r.k,
                    r.config,
                    r.median_ns / 1e3,
                    r.gbps(),
                    r.tflops(),
                    r.error_ratio,
                    if r.ok() { "" } else { "  FAIL" },
                    source
                );
                results.push(r);
            }
        }
    }
    let spv: Vec<String> = {
        let mut v: Vec<String> = results
            .iter()
            .map(|r| format!("{}_{}={}", r.kernel, r.wtype.label(), &r.spv_hash[..8]))
            .collect();
        v.sort();
        v.dedup();
        v
    };
    println!("  spv: {}", spv.join(" "));
    drop(ctx);
    let issues = validation_issue_count();
    if validation {
        println!("  validation: on, {issues} issue(s)");
    } else {
        println!("  validation: off (set VULKAN_LLM_VALIDATION=1)");
    }

    let failed = results.iter().filter(|r| !r.ok()).count();
    if failed > 0 {
        bail!("{failed} result(s) outside tolerance");
    }
    if issues > 0 {
        bail!("{issues} validation warning(s)/error(s); see log above");
    }
    Ok(())
}
