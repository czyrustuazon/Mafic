//! M2b: pinned host↔device copy bandwidth (transfer queue vs compute queue).
//!
//! Usage: `vulkan-llm-pcie [--mib <size>] [--runs <k>]` (default 256 MiB × 10)

use anyhow::{bail, Context, Result};
use vulkan_llm_runtime::{run_copy_bandwidth, validation_issue_count, DeviceContext};

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut mib: u64 = 256;
    let mut runs: usize = 10;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--mib" => mib = value()?.parse()?,
            "--runs" => runs = value()?.parse()?,
            "-h" | "--help" => {
                println!("usage: vulkan-llm-pcie [--mib <size>] [--runs <k>]");
                return Ok(());
            }
            other => bail!("unknown argument {other:?}"),
        }
    }

    let ctx = DeviceContext::bootstrap()?;
    let device = ctx.device_name().to_string_lossy().into_owned();
    let validation = ctx.validation_enabled();
    let report = run_copy_bandwidth(&ctx, mib << 20, runs)?;
    drop(ctx);
    let issues = validation_issue_count();

    println!("vulkan-llm M2b copy bandwidth");
    println!("  device:        {device}");
    println!(
        "  buffers:       {mib} MiB, host memory type {}, device memory type {}",
        report.host_memory_type, report.device_memory_type
    );
    println!("  roundtrip_ok:  {}", report.roundtrip_ok);
    for r in &report.results {
        let gpu = r
            .gpu_gbps()
            .map(|g| format!("{g:6.2} GB/s"))
            .unwrap_or_else(|| "    n/a     ".into());
        println!(
            "  {:<8} (family {}) {}: gpu {}  wall {:6.2} GB/s  (median of {})",
            r.queue,
            r.queue_family,
            r.direction.label(),
            gpu,
            r.wall_gbps(),
            r.runs
        );
    }
    if validation {
        println!("  validation:    on, {issues} issue(s)");
    } else {
        println!("  validation:    off (set VULKAN_LLM_VALIDATION=1)");
    }
    if !report.roundtrip_ok {
        bail!("round-trip copy mismatch");
    }
    if issues > 0 {
        bail!("{issues} validation warning(s)/error(s); see log above");
    }
    Ok(())
}
