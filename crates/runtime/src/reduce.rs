//! M3: subgroup-32 sum reduction, checked against a CPU reference and timed on the GPU.

use anyhow::{ensure, Context, Result};

use crate::compute::{ComputeKernel, HostBuffer, KernelDesc, Submitter};
use crate::device::DeviceContext;
use crate::spv;

/// The subgroup width every kernel is written for (NVIDIA warp = RDNA wave32).
pub const SUBGROUP_SIZE: u32 = 32;

/// Upper bound on workgroups; each thread grid-strides over the rest.
const MAX_GROUPS: u32 = 4096;

#[derive(Debug, Clone)]
pub struct ReduceResult {
    pub n: u32,
    pub workgroup_size: u32,
    pub groups: u32,
    pub gpu_sum: f64,
    pub cpu_sum: f64,
    pub sums_match: bool,
    /// `gl_SubgroupSize` as seen by the shader (must be 32).
    pub observed_subgroup_size: u32,
    pub observed_num_subgroups: u32,
    pub runs: usize,
    pub median_ns: f64,
    pub min_ns: f64,
    /// Input bytes / median GPU time.
    pub effective_gbps: f64,
    pub spv_hash: &'static str,
}

impl ReduceResult {
    pub fn ok(&self) -> bool {
        self.sums_match && self.observed_subgroup_size == SUBGROUP_SIZE
    }
}

/// Input values are small integers, so every partial sum is exact in f32 and the GPU result
/// must equal the CPU sum exactly (no tolerance needed).
pub fn reduce_input(n: u32) -> Vec<f32> {
    (0..n).map(|i| (i % 7) as f32).collect()
}

pub fn run_subgroup_reduce(
    ctx: &DeviceContext,
    n: u32,
    workgroup_size: u32,
    runs: usize,
) -> Result<ReduceResult> {
    ensure!(n > 0 && runs > 0, "n and runs must be > 0");
    ensure!(
        workgroup_size % SUBGROUP_SIZE == 0 && workgroup_size <= SUBGROUP_SIZE * SUBGROUP_SIZE,
        "workgroup size must be a multiple of {SUBGROUP_SIZE} and ≤ {} (one subgroup folds the partials)",
        SUBGROUP_SIZE * SUBGROUP_SIZE
    );
    let groups = n.div_ceil(workgroup_size).min(MAX_GROUPS);
    // Exactness: each thread sums ≤ ceil(n / threads) values ≤ 6 and each workgroup
    // ≤ workgroup_size of those; keep everything under 2^24.
    let per_thread = n.div_ceil(groups * workgroup_size) as u64;
    ensure!(
        per_thread * 6 * workgroup_size as u64 <= 1 << 24,
        "n={n} too large for the exact-sum check at this workgroup size"
    );

    let shader = spv::shader("subgroup_reduce").context("subgroup_reduce shader not embedded")?;
    let kernel = ComputeKernel::new(
        ctx,
        &KernelDesc {
            shader,
            storage_buffers: 3,
            push_constant_bytes: 4,
            spec_constants: &[(0, workgroup_size)],
            required_subgroup_size: Some(SUBGROUP_SIZE),
            workgroup_size_x: workgroup_size,
        },
    )?;

    let input = reduce_input(n);
    let src = HostBuffer::from_slice(ctx, &input)?;
    let dst = HostBuffer::zeroed(ctx, groups as u64 * 4)?;
    let stats = HostBuffer::zeroed(ctx, 2 * 4)?;
    kernel.bind(&[&src, &dst, &stats])?;

    let submitter = Submitter::new(ctx)?;
    let push = n.to_le_bytes();

    // Warm-up (pipeline first-use cost, clocks ramp), then timed runs.
    submitter.dispatch_timed(&kernel, [groups, 1, 1], &push)?;
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        times.push(submitter.dispatch_timed(&kernel, [groups, 1, 1], &push)?);
    }
    times.sort_by(f64::total_cmp);
    let median_ns = times[times.len() / 2];

    let gpu_sum: f64 = dst.as_slice::<f32>().iter().map(|&x| x as f64).sum();
    let cpu_sum: f64 = input.iter().map(|&x| x as f64).sum();
    let observed = stats.as_slice::<u32>();

    Ok(ReduceResult {
        n,
        workgroup_size,
        groups,
        gpu_sum,
        cpu_sum,
        sums_match: gpu_sum == cpu_sum,
        observed_subgroup_size: observed[0],
        observed_num_subgroups: observed[1],
        runs,
        median_ns,
        min_ns: times[0],
        effective_gbps: (n as f64 * 4.0) / median_ns,
        spv_hash: kernel.spv_hash,
    })
}
