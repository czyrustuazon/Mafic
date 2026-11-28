//! M4: GEMV (decode, M = 1) and tiled GEMM (prefill) runners. Each builds the pipeline
//! from tunables (specialization constants), uploads test data to device-local buffers,
//! times the dispatch with GPU timestamps and checks the result against the CPU.

use anyhow::{ensure, Context, Result};
use vulkan_llm_runtime::{
    shader, ComputeKernel, DeviceBuffer, DeviceContext, GpuBuffer, KernelDesc, Submitter,
    SUBGROUP_SIZE,
};

use crate::reference::{gemm_ref, gemv_ref, test_values, to_f16_bits, worst_error_ratio};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightType {
    F32,
    F16,
}

impl WeightType {
    pub fn bytes(self) -> u64 {
        match self {
            WeightType::F32 => 4,
            WeightType::F16 => 2,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            WeightType::F32 => "f32",
            WeightType::F16 => "f16",
        }
    }
}

/// GEMV tunables: workgroup size (multiple of 32) and rows per subgroup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemvConfig {
    pub wg_size: u32,
    pub rows: u32,
}

impl Default for GemvConfig {
    fn default() -> Self {
        Self { wg_size: 128, rows: 2 }
    }
}

impl GemvConfig {
    pub fn rows_per_workgroup(&self) -> u32 {
        self.wg_size / SUBGROUP_SIZE * self.rows
    }
    pub fn label(&self) -> String {
        format!("wg{} r{}", self.wg_size, self.rows)
    }
}

/// GEMM tunables: BM×BN output tile per workgroup, BK-deep shared slabs, TM×TN per thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmConfig {
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub tm: u32,
    pub tn: u32,
}

impl Default for GemmConfig {
    fn default() -> Self {
        Self { bm: 64, bn: 64, bk: 16, tm: 4, tn: 4 }
    }
}

impl GemmConfig {
    pub fn wg_size(&self) -> u32 {
        (self.bm / self.tm) * (self.bn / self.tn)
    }
    pub fn shared_bytes(&self) -> u32 {
        (self.bm + self.bn) * self.bk * 4
    }
    pub fn label(&self) -> String {
        format!("{}x{}x{} t{}x{}", self.bm, self.bn, self.bk, self.tm, self.tn)
    }
    fn validate(&self, ctx: &DeviceContext) -> Result<()> {
        ensure!(
            [self.bm, self.bn, self.bk, self.tm, self.tn].iter().all(|&v| v > 0),
            "GEMM tile sizes must be > 0: {self:?}"
        );
        ensure!(
            self.bm % self.tm == 0 && self.bn % self.tn == 0,
            "BM/BN must be multiples of TM/TN: {self:?}"
        );
        let limits = &ctx.properties.limits;
        ensure!(
            self.wg_size() <= limits.max_compute_work_group_invocations
                && self.wg_size() <= limits.max_compute_work_group_size[0],
            "GEMM workgroup {} exceeds device limits",
            self.wg_size()
        );
        ensure!(
            self.shared_bytes() <= limits.max_compute_shared_memory_size,
            "GEMM tiles need {} B shared memory, device has {}",
            self.shared_bytes(),
            limits.max_compute_shared_memory_size
        );
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct MatmulRun {
    pub kernel: &'static str,
    pub wtype: WeightType,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub config: String,
    pub runs: usize,
    pub median_ns: f64,
    pub min_ns: f64,
    /// Worst |gpu − cpu| / tolerance over the checked outputs (≤ 1 passes).
    pub error_ratio: f64,
    pub checked_outputs: usize,
    /// Bytes the kernel must move at minimum (weights + activations in + out).
    pub bytes: u64,
    pub flops: u64,
    /// Distinct weight copies cycled through during timing (defeats L2 residency).
    pub weight_copies: usize,
    pub spv_hash: &'static str,
}

impl MatmulRun {
    pub fn ok(&self) -> bool {
        self.error_ratio <= 1.0
    }
    pub fn gbps(&self) -> f64 {
        self.bytes as f64 / self.median_ns
    }
    pub fn tflops(&self) -> f64 {
        self.flops as f64 / self.median_ns / 1e3
    }
}

/// Weights are uploaded this many times over (round-robin during timing) until the copies
/// exceed this, so GEMV timings come from DRAM rather than L2 (4090 L2 = 72 MiB).
const COLD_WEIGHT_BYTES: u64 = 256 << 20;
const MAX_WEIGHT_COPIES: u64 = 32;

fn weight_bytes(values: &[f32], wtype: WeightType) -> Vec<u8> {
    match wtype {
        WeightType::F32 => bytemuck::cast_slice(values).to_vec(),
        WeightType::F16 => bytemuck::cast_slice(&to_f16_bits(values)).to_vec(),
    }
}

fn median_and_min(mut times: Vec<f64>) -> (f64, f64) {
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[0])
}

fn upload_weight_copies<'a>(
    ctx: &'a DeviceContext,
    submitter: &Submitter,
    bytes: &[u8],
    cold: bool,
) -> Result<Vec<DeviceBuffer<'a>>> {
    let len = bytes.len() as u64;
    let copies = if cold {
        COLD_WEIGHT_BYTES.div_ceil(len).clamp(1, MAX_WEIGHT_COPIES)
    } else {
        1
    };
    (0..copies)
        .map(|_| {
            let buf = DeviceBuffer::new(ctx, len)?;
            submitter.upload(&buf, bytes)?;
            Ok(buf)
        })
        .collect()
}

/// y = W·x with W: N×K. Checks every output row.
pub fn run_gemv(
    ctx: &DeviceContext,
    n: u32,
    k: u32,
    wtype: WeightType,
    cfg: GemvConfig,
    runs: usize,
) -> Result<MatmulRun> {
    ensure!(n > 0 && k > 0 && runs > 0, "n, k and runs must be > 0");
    ensure!(k % 4 == 0, "GEMV needs K % 4 == 0 (vec4 loads), got {k}");
    ensure!(
        cfg.wg_size % SUBGROUP_SIZE == 0 && cfg.rows > 0,
        "GEMV wg_size must be a multiple of {SUBGROUP_SIZE} and rows > 0: {cfg:?}"
    );
    let groups = n.div_ceil(cfg.rows_per_workgroup());
    ensure!(
        groups <= ctx.properties.limits.max_compute_work_group_count[0],
        "{groups} workgroups exceed the device limit; raise wg_size or rows"
    );

    let name = match wtype {
        WeightType::F32 => "gemv_f32",
        WeightType::F16 => "gemv_f16",
    };
    let kernel = ComputeKernel::new(
        ctx,
        &KernelDesc {
            shader: shader(name).with_context(|| format!("{name} not embedded"))?,
            storage_buffers: 3,
            push_constant_bytes: 8,
            spec_constants: &[(0, cfg.wg_size), (1, cfg.rows)],
            required_subgroup_size: Some(SUBGROUP_SIZE),
            workgroup_size_x: cfg.wg_size,
        },
    )?;

    let (nu, ku) = (n as usize, k as usize);
    let w = test_values(nu * ku, 11);
    let x = test_values(ku, 23);
    let submitter = Submitter::new(ctx)?;
    let weights = upload_weight_copies(ctx, &submitter, &weight_bytes(&w, wtype), true)?;
    let xb = DeviceBuffer::new(ctx, k as u64 * 4)?;
    submitter.upload(&xb, bytemuck::cast_slice(&x))?;
    let yb = DeviceBuffer::new(ctx, n as u64 * 4)?;
    let push: Vec<u8> = [n, k].iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut times = Vec::with_capacity(runs);
    for i in 0..=runs {
        kernel.bind(&[&weights[i % weights.len()] as &dyn GpuBuffer, &xb, &yb])?;
        let t = submitter.dispatch_timed(&kernel, [groups, 1, 1], &push)?;
        if i > 0 {
            times.push(t); // run 0 is warm-up
        }
    }
    let (median_ns, min_ns) = median_and_min(times);

    let y: Vec<f32> = bytemuck::cast_slice(&submitter.download(&yb)?).to_vec();
    let rows: Vec<usize> = (0..nu).collect();
    let reference = gemv_ref(&w, &x, ku, &rows);

    Ok(MatmulRun {
        kernel: "gemv",
        wtype,
        m: 1,
        n,
        k,
        config: cfg.label(),
        runs,
        median_ns,
        min_ns,
        error_ratio: worst_error_ratio(&y, &reference, ku),
        checked_outputs: nu,
        bytes: n as u64 * k as u64 * wtype.bytes() + k as u64 * 4 + n as u64 * 4,
        flops: 2 * n as u64 * k as u64,
        weight_copies: weights.len(),
        spv_hash: kernel.spv_hash,
    })
}

/// Which rows of C to check against the CPU (full checks of big prefill shapes are slow).
#[derive(Debug, Clone, Copy)]
pub enum Check {
    All,
    /// About this many evenly spaced rows, always including the first and last.
    SampledRows(usize),
}

/// C = A·Bᵀ with A: M×K (f32 activations), B: N×K weights, C: M×N.
#[allow(clippy::too_many_arguments)]
pub fn run_gemm(
    ctx: &DeviceContext,
    m: u32,
    n: u32,
    k: u32,
    wtype: WeightType,
    cfg: GemmConfig,
    runs: usize,
    check: Check,
) -> Result<MatmulRun> {
    ensure!(m > 0 && n > 0 && k > 0 && runs > 0, "m, n, k and runs must be > 0");
    cfg.validate(ctx)?;
    let groups = [n.div_ceil(cfg.bn), m.div_ceil(cfg.bm), 1];
    let limits = &ctx.properties.limits.max_compute_work_group_count;
    ensure!(
        groups[0] <= limits[0] && groups[1] <= limits[1],
        "GEMM grid {groups:?} exceeds device limits"
    );

    let name = match wtype {
        WeightType::F32 => "gemm_f32",
        WeightType::F16 => "gemm_f16",
    };
    let kernel = ComputeKernel::new(
        ctx,
        &KernelDesc {
            shader: shader(name).with_context(|| format!("{name} not embedded"))?,
            storage_buffers: 3,
            push_constant_bytes: 12,
            spec_constants: &[
                (0, cfg.wg_size()),
                (1, cfg.bm),
                (2, cfg.bn),
                (3, cfg.bk),
                (4, cfg.tm),
                (5, cfg.tn),
            ],
            required_subgroup_size: None,
            workgroup_size_x: cfg.wg_size(),
        },
    )?;

    let (mu, nu, ku) = (m as usize, n as usize, k as usize);
    let a = test_values(mu * ku, 31);
    let b = test_values(nu * ku, 47);
    let submitter = Submitter::new(ctx)?;
    let ab = DeviceBuffer::new(ctx, m as u64 * k as u64 * 4)?;
    submitter.upload(&ab, bytemuck::cast_slice(&a))?;
    // f16 weights are read as packed u32 pairs: round the buffer up to 4 bytes.
    let mut b_bytes = weight_bytes(&b, wtype);
    b_bytes.resize(b_bytes.len().next_multiple_of(4), 0);
    let bb = upload_weight_copies(ctx, &submitter, &b_bytes, false)?.remove(0);
    let cb = DeviceBuffer::new(ctx, m as u64 * n as u64 * 4)?;
    kernel.bind(&[&ab as &dyn GpuBuffer, &bb, &cb])?;
    let push: Vec<u8> = [m, n, k].iter().flat_map(|v| v.to_le_bytes()).collect();

    submitter.dispatch_timed(&kernel, groups, &push)?; // warm-up
    let times = (0..runs)
        .map(|_| submitter.dispatch_timed(&kernel, groups, &push))
        .collect::<Result<Vec<_>>>()?;
    let (median_ns, min_ns) = median_and_min(times);

    let c: Vec<f32> = bytemuck::cast_slice(&submitter.download(&cb)?).to_vec();
    let rows: Vec<usize> = match check {
        Check::All => (0..mu).collect(),
        Check::SampledRows(count) => {
            let count = count.clamp(2, mu.max(2));
            let mut r: Vec<usize> = (0..count).map(|i| i * (mu - 1) / (count - 1)).collect();
            r.dedup();
            r
        }
    };
    let reference = gemm_ref(&a, &b, nu, ku, &rows);
    let gpu: Vec<f32> = rows
        .iter()
        .flat_map(|&r| c[r * nu..(r + 1) * nu].iter().copied())
        .collect();

    Ok(MatmulRun {
        kernel: "gemm",
        wtype,
        m,
        n,
        k,
        config: cfg.label(),
        runs,
        median_ns,
        min_ns,
        error_ratio: worst_error_ratio(&gpu, &reference, ku),
        checked_outputs: gpu.len(),
        bytes: (m as u64 * k as u64 + m as u64 * n as u64) * 4 + n as u64 * k as u64 * wtype.bytes(),
        flops: 2 * m as u64 * n as u64 * k as u64,
        weight_copies: 1,
        spv_hash: kernel.spv_hash,
    })
}
