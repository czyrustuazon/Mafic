//! M5: roofline report. Measures this device's DRAM read bandwidth and FP32 FMA peak, then
//! runs the tuned (M4b profile) GEMV and GEMM over the Qwen3-30B-A3B shapes and reports
//! each as % of its attainable roof, tagged memory- or math-bound.
//!
//! Usage: `vulkan-llm-roofline [--runs K] [--wtype f16|f32|all]`

use anyhow::{bail, Context, Result};
use vulkan_llm_kernels::profile::KernelProfiles;
use vulkan_llm_kernels::roofline::{measure_peaks, measure_pinned_read_bandwidth, place};
use vulkan_llm_kernels::shapes::{PREFILL_M, QWEN3_30B_A3B};
use vulkan_llm_kernels::{run_gemm, run_gemv, Check, WeightType};
use vulkan_llm_runtime::DeviceContext;

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let mut runs = 50usize;
    let mut wtypes = vec![WeightType::F16, WeightType::F32];
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--runs" => runs = value()?.parse()?,
            "--pinned" => {}
            "--wtype" => {
                wtypes = match value()?.as_str() {
                    "f16" => vec![WeightType::F16],
                    "f32" => vec![WeightType::F32],
                    "all" => vec![WeightType::F16, WeightType::F32],
                    other => bail!("unknown weight type {other:?}"),
                }
            }
            "-h" | "--help" => {
                println!("usage: vulkan-llm-roofline [--runs K] [--wtype f16|f32|all]");
                return Ok(());
            }
            other => bail!("unknown argument {other:?}"),
        }
    }

    let ctx = DeviceContext::bootstrap()?;
    let profiles = KernelProfiles::load_for(&ctx)?;
    if std::env::args().any(|a| a == "--pinned") {
        // M12: compute-shader reads of pinned system memory over PCIe (256 MiB).
        let bw = measure_pinned_read_bandwidth(&ctx, 256 << 20, 20)?;
        println!("pinned host read (shader, PCIe): {bw:.1} GB/s");
        return Ok(());
    }
    let peaks = measure_peaks(&ctx)?;
    println!("vulkan-llm M5 roofline — {}", ctx.device_name().to_string_lossy());
    println!(
        "  measured peaks: DRAM read {:.0} GB/s, FP32 FMA {:.1} TFLOP/s (ridge {:.1} FLOP/B)",
        peaks.read_gbps,
        peaks.fp32_tflops,
        peaks.fp32_tflops * 1e3 / peaks.read_gbps
    );
    println!(
        "  profile: {} usable rows ({} stale)",
        profiles.len(),
        profiles.stale
    );
    println!(
        "  {:<4} {:<3} {:<22} {:>5} {:>7} {:>5}  {:>8} {:>9} {:>9} {:>8} {:>7} {:>6}",
        "kern", "w", "tensor", "M", "N", "K", "FLOP/B", "GB/s", "TFLOP/s", "roof", "% roof", "bound"
    );
    for kernel in ["gemv", "gemm"] {
        for &wtype in &wtypes {
            for shape in QWEN3_30B_A3B {
                let r = if kernel == "gemv" {
                    let cfg = profiles.gemv(wtype, shape.n, shape.k).config;
                    run_gemv(&ctx, shape.n, shape.k, wtype, cfg, runs)?
                } else {
                    if shape.n > 100_000 {
                        continue;
                    }
                    let cfg = profiles.gemm(wtype, PREFILL_M, shape.n, shape.k).config;
                    run_gemm(&ctx, PREFILL_M, shape.n, shape.k, wtype, cfg, runs, Check::SampledRows(16))?
                };
                if !r.ok() {
                    bail!("{kernel} {} {} failed the CPU check", wtype.label(), shape.name);
                }
                let p = place(&r, &peaks);
                println!(
                    "  {:<4} {:<3} {:<22} {:>5} {:>7} {:>5}  {:>8.2} {:>9.1} {:>9.2} {:>8.2} {:>6.1}% {:>6}",
                    kernel,
                    wtype.label(),
                    shape.name,
                    r.m,
                    r.n,
                    r.k,
                    p.intensity,
                    r.gbps(),
                    p.achieved_tflops,
                    p.attainable_tflops,
                    p.pct_of_attainable,
                    p.bound
                );
            }
        }
    }
    Ok(())
}
