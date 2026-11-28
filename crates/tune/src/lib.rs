//! Autotune harness (M4a): sweep a bounded grid of specialization constants per kernel and
//! shape, keep the fastest config that matches the CPU, and persist it to the per-device
//! profile DB. Protocol: docs/strategy/autotuning.md.

pub use vulkan_llm_kernels::profile_db as db;
pub mod grid;

use anyhow::{ensure, Result};
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::time::{SystemTime, UNIX_EPOCH};

use vulkan_llm_kernels::qbench::QGemvProblem;
use vulkan_llm_kernels::quant::QType;
use vulkan_llm_kernels::shapes::WeightShape;
use vulkan_llm_kernels::{
    Check, GemmConfig, GemmProblem, GemvConfig, GemvProblem, MatmulRun, Timing, WeightType,
};
use vulkan_llm_runtime::{DeviceContext, Submitter, SUBGROUP_SIZE};

use db::{Entry, Shape};
use grid::Grid;

pub use vulkan_llm_kernels::profile::{dtype_label, gemm_params, gemv_params};

/// Result of sweeping one (kernel, dtype, shape).
pub struct Outcome {
    pub entry: Entry,
    pub best: MatmulRun,
    pub default: MatmulRun,
}

/// Shared sweep settings.
#[derive(Debug, Clone, Copy)]
pub struct SweepSettings {
    pub grid: Grid,
    pub timing: Timing,
}

/// Run every config (the first must be the default), skipping ones that fail to build or
/// miss the CPU tolerance. Returns `(default, best, failed_count)`.
fn sweep<C: Copy + Debug>(
    configs: &[C],
    mut run: impl FnMut(C) -> Result<MatmulRun>,
) -> Result<(MatmulRun, (C, MatmulRun), usize)> {
    ensure!(!configs.is_empty(), "empty grid");
    let mut default = None;
    let mut best: Option<(C, MatmulRun)> = None;
    let mut failed = 0;
    for (i, &cfg) in configs.iter().enumerate() {
        match run(cfg) {
            Ok(r) if r.ok() => {
                if i == 0 {
                    default = Some(r.clone());
                }
                if best.as_ref().map_or(true, |(_, b)| r.median_ns < b.median_ns) {
                    best = Some((cfg, r));
                }
            }
            Ok(r) => {
                log::warn!("{cfg:?}: outside tolerance (error ratio {:.3}), skipped", r.error_ratio);
                failed += 1;
            }
            Err(e) => {
                log::debug!("{cfg:?}: {e:#}");
                failed += 1;
            }
        }
        if i == 0 && default.is_none() {
            anyhow::bail!("default config {cfg:?} failed; it is the runtime fallback, fix it first");
        }
    }
    Ok((default.unwrap(), best.expect("default succeeded"), failed))
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

#[allow(clippy::too_many_arguments)]
fn entry(
    ctx: &DeviceContext,
    kernel: &str,
    dtype: String,
    subgroup_size: Option<u32>,
    shape: Shape,
    tensor: &str,
    params: BTreeMap<String, u32>,
    default_params: BTreeMap<String, u32>,
    best: &MatmulRun,
    default: &MatmulRun,
    tried: usize,
    failed: usize,
    settings: SweepSettings,
) -> Entry {
    Entry {
        kernel_id: kernel.into(),
        variant: "scalar".into(),
        dtype,
        subgroup_size,
        shape,
        shape_bucket: shape.bucket(),
        tensor: tensor.into(),
        params,
        median_ns: best.median_ns,
        default_params,
        default_median_ns: default.median_ns,
        speedup_vs_default: default.median_ns / best.median_ns,
        configs_tried: tried,
        configs_failed: failed,
        grid: settings.grid.label().into(),
        warmup: settings.timing.warmup,
        runs: settings.timing.runs,
        spv_hash: best.spv_hash.into(),
        fingerprint: ctx.fingerprint(),
        created_unix: now_unix(),
    }
}

pub fn tune_gemv(
    ctx: &DeviceContext,
    submitter: &Submitter,
    shape: &WeightShape,
    wtype: WeightType,
    configs: &[GemvConfig],
    settings: SweepSettings,
) -> Result<Outcome> {
    let problem = GemvProblem::new(ctx, submitter, shape.n, shape.k, wtype)?;
    let (default, (cfg, best), failed) =
        sweep(configs, |c| problem.run(ctx, submitter, c, settings.timing))?;
    let entry = entry(
        ctx,
        "gemv",
        dtype_label(wtype),
        Some(SUBGROUP_SIZE),
        Shape { m: 1, n: shape.n, k: shape.k },
        shape.name,
        gemv_params(&cfg),
        gemv_params(&configs[0]),
        &best,
        &default,
        configs.len(),
        failed,
        settings,
    );
    Ok(Outcome { entry, best, default })
}

#[allow(clippy::too_many_arguments)]
pub fn tune_gemm(
    ctx: &DeviceContext,
    submitter: &Submitter,
    m: u32,
    shape: &WeightShape,
    wtype: WeightType,
    configs: &[GemmConfig],
    settings: SweepSettings,
) -> Result<Outcome> {
    let problem = GemmProblem::new(ctx, submitter, m, shape.n, shape.k, wtype, Check::SampledRows(32))?;
    let (default, (cfg, best), failed) =
        sweep(configs, |c| problem.run(ctx, submitter, c, settings.timing))?;
    let entry = entry(
        ctx,
        "gemm",
        dtype_label(wtype),
        None,
        Shape { m, n: shape.n, k: shape.k },
        shape.name,
        gemm_params(&cfg),
        gemm_params(&configs[0]),
        &best,
        &default,
        configs.len(),
        failed,
        settings,
    );
    Ok(Outcome { entry, best, default })
}

/// M6a: sweep the quantized/batched GEMV (`gemv_q_<type>`) for one weight shape.
pub fn tune_gemv_q(
    ctx: &DeviceContext,
    submitter: &Submitter,
    name: &str,
    q: QType,
    n: u32,
    k: u32,
    configs: &[GemvConfig],
    settings: SweepSettings,
) -> Result<Outcome> {
    let problem = QGemvProblem::new(ctx, submitter, q, n, k)?;
    let (default, (cfg, best), failed) =
        sweep(configs, |c| problem.run(ctx, submitter, c, settings.timing))?;
    let entry = entry(
        ctx,
        "gemv_q",
        q.label().to_string(),
        Some(SUBGROUP_SIZE),
        Shape { m: 1, n, k },
        name,
        gemv_params(&cfg),
        gemv_params(&configs[0]),
        &best,
        &default,
        configs.len(),
        failed,
        settings,
    );
    Ok(Outcome { entry, best, default })
}
