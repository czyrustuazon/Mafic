//! M6a: benchmark problem for the quantized GEMV (`gemv_q_<type>`), so the tuner can sweep
//! its workgroup/rows configs the same way it sweeps the f16/f32 GEMV.

use anyhow::{Context, Result};
use vulkan_llm_runtime::{
    shader, AsRange, DescriptorArena, DeviceBuffer, DeviceContext, KernelDesc, Pipeline,
    Recorder, Submitter, SUBGROUP_SIZE,
};

use crate::matmul::{GemvConfig, MatmulRun, Timing, WeightType};
use crate::quant::{dequantize, random_weights, QType};
use crate::reference::{gemv_ref, test_values, worst_error_ratio, Reference};

/// Weights are uploaded several times (≥ 256 MiB total, ≤ 32 copies) and rotated so
/// timings come from DRAM, not L2.
const COLD_BYTES: u64 = 256 << 20;

pub struct QGemvProblem<'a> {
    pub q: QType,
    pub n: u32,
    pub k: u32,
    weights: Vec<DeviceBuffer<'a>>,
    x: DeviceBuffer<'a>,
    y: DeviceBuffer<'a>,
    reference: Reference,
}

impl<'a> QGemvProblem<'a> {
    pub fn new(ctx: &'a DeviceContext, sub: &Submitter, q: QType, n: u32, k: u32) -> Result<Self> {
        let (nu, ku) = (n as usize, k as usize);
        let wb = random_weights(q, nu, ku, 77);
        let wf = dequantize(q, &wb);
        let x = test_values(ku, 78);
        let copies = COLD_BYTES.div_ceil(wb.len() as u64).clamp(1, 32);
        let weights = (0..copies)
            .map(|_| {
                let b = DeviceBuffer::new(ctx, wb.len() as u64)?;
                sub.upload(&b, &wb)?;
                Ok(b)
            })
            .collect::<Result<Vec<_>>>()?;
        let xb = DeviceBuffer::new(ctx, k as u64 * 4)?;
        sub.upload(&xb, bytemuck::cast_slice(&x))?;
        let rows: Vec<usize> = (0..nu).collect();
        Ok(Self {
            q,
            n,
            k,
            weights,
            x: xb,
            y: DeviceBuffer::new(ctx, n as u64 * 4)?,
            reference: gemv_ref(&wf, &x, ku, &rows),
        })
    }

    /// Time `cfg` (one column, M = 1) and check every output. The returned run's
    /// `wtype` is a placeholder; the weight type is `self.q`.
    pub fn run(&self, ctx: &DeviceContext, sub: &Submitter, cfg: GemvConfig, timing: Timing) -> Result<MatmulRun> {
        anyhow::ensure!(cfg.wg_size % SUBGROUP_SIZE == 0 && cfg.rows > 0, "bad config {cfg:?}");
        let name = format!("gemv_q_{}", self.q.label());
        let pipe = Pipeline::new(
            ctx,
            &KernelDesc {
                shader: shader(&name).with_context(|| format!("{name} not embedded"))?,
                storage_buffers: crate::ops::GEMV_BUFFERS,
                push_constant_bytes: crate::ops::GEMV_PUSH_BYTES,
                spec_constants: &[(0, cfg.wg_size), (1, cfg.rows)],
                required_subgroup_size: Some(SUBGROUP_SIZE),
                workgroup_size_x: cfg.wg_size,
            },
        )?;
        let groups = self.n.div_ceil(cfg.rows_per_workgroup());
        anyhow::ensure!(
            groups <= ctx.properties.limits.max_compute_work_group_count[0],
            "{groups} workgroups exceed the device limit"
        );
        sub.upload(&self.y, bytemuck::cast_slice(&vec![f32::NAN; self.n as usize]))?;
        let push: Vec<u8> = [self.n, self.k, 1, 0, 0, 0, 0, 0, 1, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut rec = Recorder::new(ctx)?;
        let mut arena = DescriptorArena::new(ctx);
        let mut times = Vec::with_capacity(timing.runs);
        for i in 0..timing.warmup + timing.runs {
            arena.reset()?;
            let w = &self.weights[i % self.weights.len()];
            let set = arena.bind(&pipe, &[w.whole(), self.x.whole(), self.y.whole(), w.whole(), w.whole(), w.whole()])?;
            rec.begin()?;
            rec.dispatch(&pipe, set, [groups, 1, 1], &push)?;
            let t = rec.submit_wait()?.context("no GPU timestamps")?;
            if i >= timing.warmup {
                times.push(t);
            }
        }
        times.sort_by(f64::total_cmp);
        let y: Vec<f32> = bytemuck::cast_slice(&sub.download(&self.y)?).to_vec();
        let (n, k) = (self.n as u64, self.k as u64);
        Ok(MatmulRun {
            kernel: "gemv_q",
            wtype: WeightType::F32,
            m: 1,
            n: self.n,
            k: self.k,
            config: cfg.label(),
            runs: timing.runs,
            median_ns: times[times.len() / 2],
            min_ns: times[0],
            error_ratio: worst_error_ratio(&y, &self.reference, self.k as usize),
            checked_outputs: y.len(),
            bytes: self.q.matrix_bytes(self.n as usize, self.k as usize) as u64 + k * 4 + n * 4,
            flops: 2 * n * k,
            weight_copies: self.weights.len(),
            spv_hash: pipe.spv_hash,
        })
    }
}
