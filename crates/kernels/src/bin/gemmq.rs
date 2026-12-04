//! Prefill GEMM benchmark: times `Ops::gemm_q` (tensor-core `gemm_qcm` when the device has
//! cooperative matrices, else the scalar `gemm_q`) on the prefill shapes of Qwen3-8B and
//! Qwen3-Coder-30B-A3B, dense and MoE-grouped, and reports ms and TFLOP/s.
//!
//! Each shape is checked against the scalar FP32 GEMM (relative error of the whole output,
//! which on the tensor-core path reflects the f16 inputs).
//!
//! GEMMQ_NOCHECK=1 skips the error check (kernel experiments).
//!
//! Usage: vulkan-llm-gemmq [--m 512] [--runs 20] [--filter SUBSTR] [--scalar]

use anyhow::{bail, ensure, Context, Result};
use vulkan_llm_kernels::ops::{moe_group_words, GemvConfigs, Ops};
use vulkan_llm_kernels::quant::{random_weights, QType};
use vulkan_llm_kernels::reference::test_values;
use vulkan_llm_runtime::{AsRange, DescriptorArena, DeviceBuffer, DeviceContext, Recorder, Submitter};

/// (label, type, n, k, experts; 0 = dense). Grouped shapes route each of `m` tokens to 8 of
/// `experts` experts (m·8 slots).
const SHAPES: &[(&str, QType, u32, u32, u32)] = &[
    ("8b attn_q / attn_output", QType::Q4K, 4096, 4096, 0),
    ("8b attn_k", QType::Q4K, 1024, 4096, 0),
    ("8b attn_v", QType::Q6K, 1024, 4096, 0),
    ("8b ffn_gate+up fused", QType::Q4K, 24576, 4096, 0),
    ("8b ffn_down q6k", QType::Q6K, 4096, 12288, 0),
    ("8b ffn_down q4k", QType::Q4K, 4096, 12288, 0),
    ("30b attn_q", QType::Q4K, 4096, 2048, 0),
    ("30b attn_k", QType::Q4K, 512, 2048, 0),
    ("30b attn_output", QType::Q4K, 2048, 4096, 0),
    ("30b moe gate+up", QType::Q4K, 1536, 2048, 128),
    ("30b moe down q6k", QType::Q6K, 2048, 768, 128),
    ("30b moe down q4k", QType::Q4K, 2048, 768, 128),
];
const TOP_K: u32 = 8;

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let (mut m, mut runs, mut filter, mut scalar) = (512u32, 20usize, String::new(), false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--m" => m = val()?.parse()?,
            "--runs" => runs = val()?.parse()?,
            "--filter" => filter = val()?,
            "--scalar" => scalar = true,
            other => bail!("unknown argument {other:?}"),
        }
    }
    let ctx = DeviceContext::bootstrap()?;
    let sub = Submitter::new(&ctx)?;
    let mut ops = Ops::new(&ctx, GemvConfigs::default())?;
    if scalar {
        ops.disable_coopmat();
    }
    let mut refops = Ops::new(&ctx, GemvConfigs::default())?;
    refops.disable_coopmat();
    println!("gemm_q on {} ({}), m = {m}", ctx.device_name().to_string_lossy(), if ops.uses_coopmat() { "tensor cores" } else { "scalar" });
    println!("{:<26} {:>6} {:>6} {:>4} {:>9} {:>9} {:>9}", "shape", "n", "k", "E", "ms", "TFLOP/s", "rel err");
    let mut total_ms = 0.0;
    for &(label, q, n, k, experts) in SHAPES {
        if !label.contains(&filter) {
            continue;
        }
        let e = experts.max(1);
        let rows = if experts > 0 { m * TOP_K } else { m };
        let w = upload(&ctx, &sub, &random_weights(q, (e * n) as usize, k as usize, 5))?;
        let a = upload(&ctx, &sub, bytemuck::cast_slice(&test_values((m * k) as usize, 6)))?;
        let c = DeviceBuffer::new(&ctx, rows as u64 * n as u64 * 4)?;
        let cref = DeviceBuffer::new(&ctx, rows as u64 * n as u64 * 4)?;
        let mut rec = Recorder::new(&ctx)?;
        let mut ar = DescriptorArena::new(&ctx);
        // Grouping (MoE): each token picks 8 distinct experts, spread unevenly like real
        // routing (a skewed hash).
        let grp = if experts > 0 {
            let ids: Vec<u32> = (0..m).flat_map(|t| (0..TOP_K).map(move |j| ((t * 31 + j * j * 17 + (t / 7) * 3) % experts))).collect();
            let idb = upload(&ctx, &sub, bytemuck::cast_slice(&ids))?;
            let g = DeviceBuffer::new(&ctx, moe_group_words(rows, experts) * 4)?;
            rec.begin()?;
            ops.moe_group(&mut rec, &mut ar, idb.whole(), g.whole(), rows, experts)?;
            rec.submit_wait()?;
            ar.reset()?;
            let g2 = DeviceBuffer::new(&ctx, moe_group_words(rows, experts) * 4)?;
            rec.begin()?;
            refops.moe_group(&mut rec, &mut ar, idb.whole(), g2.whole(), rows, experts)?;
            rec.submit_wait()?;
            Some((g, g2))
        } else {
            None
        };
        let x_div = if experts > 0 { TOP_K } else { 1 };
        let mut times = Vec::new();
        // REPS back-to-back dispatches per submit (the GPU clocks down between short
        // submits), timed together.
        const REPS: usize = 10;
        for i in 0..runs + 3 {
            ar.reset()?;
            rec.begin()?;
            for _ in 0..REPS {
                ops.gemm_q(&mut rec, &mut ar, q, w.whole(), a.whole(), c.whole(), grp.as_ref().map(|g| (g.0.whole(), experts)), rows, n, k, x_div, false)?;
                rec.barrier();
            }
            let ns = rec.submit_wait()?.context("no GPU timestamps")?;
            if i >= 3 {
                times.push(ns / REPS as f64);
            }
        }
        ar.reset()?;
        rec.begin()?;
        refops.gemm_q(&mut rec, &mut ar, q, w.whole(), a.whole(), cref.whole(), grp.as_ref().map(|g| (g.1.whole(), experts)), rows, n, k, x_div, false)?;
        rec.submit_wait()?;
        let (got, want) = (read_f32(&sub, &c)?, read_f32(&sub, &cref)?);
        let (mut num, mut den) = (0f64, 0f64);
        for (g, w) in got.iter().zip(&want) {
            num += ((g - w) as f64).powi(2);
            den += (*w as f64).powi(2);
        }
        let rel = (num / den.max(1e-30)).sqrt();
        if std::env::var_os("GEMMQ_NOCHECK").is_none() {
            ensure!(rel.is_finite() && rel < 1e-2, "{label}: relative error {rel:.2e}");
        }
        times.sort_by(f64::total_cmp);
        let ms = times[times.len() / 2] / 1e6;
        total_ms += ms;
        let flops = 2.0 * rows as f64 * n as f64 * k as f64;
        println!("{label:<26} {n:>6} {k:>6} {experts:>4} {ms:>9.3} {:>9.1} {rel:>9.1e}", flops / ms / 1e9);
    }
    println!("total {total_ms:.3} ms");
    Ok(())
}

fn upload<'a>(ctx: &'a DeviceContext, sub: &Submitter, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let b = DeviceBuffer::new(ctx, bytes.len() as u64)?;
    sub.upload(&b, bytes)?;
    Ok(b)
}

fn read_f32(sub: &Submitter, b: &DeviceBuffer) -> Result<Vec<f32>> {
    Ok(bytemuck::cast_slice(&sub.download(b)?).to_vec())
}
