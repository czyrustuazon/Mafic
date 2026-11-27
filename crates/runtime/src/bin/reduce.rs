//! M3: subgroup-32 reduction vs CPU, timed with GPU timestamps.
//!
//! Usage: `vulkan-llm-reduce [--n <elements>] [--wg <workgroup size>] [--runs <k>]`

use anyhow::{bail, Context, Result};
use vulkan_llm_runtime::{run_subgroup_reduce, validation_issue_count, DeviceContext};

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut n: u32 = 1 << 22;
    let mut wg: u32 = 256;
    let mut runs: usize = 20;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--n" => n = value()?.parse()?,
            "--wg" => wg = value()?.parse()?,
            "--runs" => runs = value()?.parse()?,
            "-h" | "--help" => {
                println!("usage: vulkan-llm-reduce [--n <elements>] [--wg <size>] [--runs <k>]");
                return Ok(());
            }
            other => bail!("unknown argument {other:?}"),
        }
    }

    let ctx = DeviceContext::bootstrap()?;
    let device = ctx.device_name().to_string_lossy().into_owned();
    let validation = ctx.validation_enabled();
    let r = run_subgroup_reduce(&ctx, n, wg, runs)?;
    drop(ctx);
    let issues = validation_issue_count();

    println!("vulkan-llm M3 subgroup reduce");
    println!("  device:           {device}");
    println!("  n:                {} ({:.1} MiB f32)", r.n, r.n as f64 * 4.0 / (1 << 20) as f64);
    println!("  workgroup:        {} x {} groups", r.workgroup_size, r.groups);
    println!(
        "  subgroup:         {} lanes, {} per workgroup (required 32)",
        r.observed_subgroup_size, r.observed_num_subgroups
    );
    println!("  gpu_sum:          {}", r.gpu_sum);
    println!("  cpu_sum:          {}", r.cpu_sum);
    println!("  sums_match:       {}", r.sums_match);
    println!(
        "  gpu_time:         median {:.1} us, min {:.1} us over {} runs",
        r.median_ns / 1e3,
        r.min_ns / 1e3,
        r.runs
    );
    println!("  effective_bw:     {:.1} GB/s", r.effective_gbps);
    println!("  spv_hash:         {}", r.spv_hash);
    if validation {
        println!("  validation:       on, {issues} issue(s)");
    } else {
        println!("  validation:       off (set VULKAN_LLM_VALIDATION=1)");
    }

    if !r.ok() {
        bail!("reduction check failed");
    }
    if issues > 0 {
        bail!("{issues} validation warning(s)/error(s); see log above");
    }
    Ok(())
}
