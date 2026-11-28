//! M5: measured device peaks (DRAM read bandwidth, FP32 FMA throughput) and roofline
//! placement of kernel runs against them.

use anyhow::{Context, Result};
use vulkan_llm_runtime::{shader, ComputeKernel, DeviceBuffer, DeviceContext, GpuBuffer, KernelDesc, Submitter};

use crate::matmul::MatmulRun;

#[derive(Debug, Clone, Copy)]
pub struct Peaks {
    /// Best measured DRAM read bandwidth, GB/s.
    pub read_gbps: f64,
    /// Best measured FP32 FMA throughput, TFLOP/s.
    pub fp32_tflops: f64,
}

const WG: u32 = 256;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Read `bytes` (should be ≫ L2) with several grid sizes; best median wins.
pub fn measure_read_bandwidth(ctx: &DeviceContext, bytes: u64, runs: usize) -> Result<f64> {
    measure_read_impl(ctx, bytes, runs, false)
}

/// M12: bandwidth of compute-shader reads straight from pinned system memory over PCIe (the
/// zero-copy path for streamed expert weights), same kernel as the DRAM probe.
pub fn measure_pinned_read_bandwidth(ctx: &DeviceContext, bytes: u64, runs: usize) -> Result<f64> {
    measure_read_impl(ctx, bytes, runs, true)
}

fn measure_read_impl(ctx: &DeviceContext, bytes: u64, runs: usize, pinned: bool) -> Result<f64> {
    let kernel = ComputeKernel::new(
        ctx,
        &KernelDesc {
            shader: shader("peak_read").context("peak_read not embedded")?,
            storage_buffers: 2,
            push_constant_bytes: 4,
            spec_constants: &[(0, WG)],
            required_subgroup_size: None,
            workgroup_size_x: WG,
        },
    )?;
    let n4 = (bytes / 16) as u32;
    let submitter = Submitter::new(ctx)?;
    let (dev, host);
    let src: &dyn GpuBuffer = if pinned {
        let mut h = vulkan_llm_runtime::HostBuffer::pinned(ctx, n4 as u64 * 16)?;
        h.bytes_mut().fill(0);
        host = h;
        &host
    } else {
        let d = DeviceBuffer::new(ctx, n4 as u64 * 16)?;
        // Contents don't matter for bandwidth, but keep them finite and defined.
        let chunk = vec![0u8; 64 << 20];
        let mut uploaded = 0u64;
        while uploaded < d.size {
            let len = chunk.len().min((d.size - uploaded) as usize);
            upload_at(&submitter, &d, uploaded, &chunk[..len])?;
            uploaded += len as u64;
        }
        dev = d;
        &dev
    };
    let max_groups = ctx.properties.limits.max_compute_work_group_count[0];
    let mut best = 0.0f64;
    for groups in [1024u32, 4096, 16384, 65535] {
        let groups = groups.min(max_groups);
        let dst = DeviceBuffer::new(ctx, groups as u64 * WG as u64 * 4)?;
        kernel.bind(&[src, &dst])?;
        let push = n4.to_le_bytes();
        for _ in 0..5 {
            submitter.dispatch_timed(&kernel, [groups, 1, 1], &push)?;
        }
        let times = (0..runs)
            .map(|_| submitter.dispatch_timed(&kernel, [groups, 1, 1], &push))
            .collect::<Result<Vec<_>>>()?;
        best = best.max(n4 as f64 * 16.0 / median(times));
    }
    Ok(best)
}

/// Upload into `dst` at `offset` (Submitter::upload writes at 0, so go through a temporary
/// buffer copy region instead).
fn upload_at(submitter: &Submitter, dst: &DeviceBuffer, offset: u64, data: &[u8]) -> Result<()> {
    submitter.upload_at(dst, offset, data)
}

pub fn measure_fp32_fma(ctx: &DeviceContext, runs: usize) -> Result<f64> {
    let kernel = ComputeKernel::new(
        ctx,
        &KernelDesc {
            shader: shader("peak_fma").context("peak_fma not embedded")?,
            storage_buffers: 1,
            push_constant_bytes: 12,
            spec_constants: &[(0, WG)],
            required_subgroup_size: None,
            workgroup_size_x: WG,
        },
    )?;
    let groups = 4096u32.min(ctx.properties.limits.max_compute_work_group_count[0]);
    let threads = groups as u64 * WG as u64;
    let dst = DeviceBuffer::new(ctx, threads * 4)?;
    kernel.bind(&[&dst as &dyn GpuBuffer])?;
    let submitter = Submitter::new(ctx)?;
    let iters = 4096u32;
    let mut push = Vec::with_capacity(12);
    push.extend_from_slice(&iters.to_le_bytes());
    push.extend_from_slice(&0.999_9f32.to_le_bytes());
    push.extend_from_slice(&1e-4f32.to_le_bytes());
    for _ in 0..5 {
        submitter.dispatch_timed(&kernel, [groups, 1, 1], &push)?;
    }
    let times = (0..runs)
        .map(|_| submitter.dispatch_timed(&kernel, [groups, 1, 1], &push))
        .collect::<Result<Vec<_>>>()?;
    let flops = threads as f64 * iters as f64 * 8.0 * 2.0;
    Ok(flops / median(times) / 1e3)
}

pub fn measure_peaks(ctx: &DeviceContext) -> Result<Peaks> {
    // 1 GiB, or half the max allocation on devices with a smaller cap.
    let max_alloc = ctx.max_memory_allocation_size();
    let bytes = (1u64 << 30).min(max_alloc / 2);
    Ok(Peaks {
        read_gbps: measure_read_bandwidth(ctx, bytes, 20)?,
        fp32_tflops: measure_fp32_fma(ctx, 20)?,
    })
}

/// Where a run sits on the roofline.
#[derive(Debug, Clone)]
pub struct Placement {
    /// FLOPs per byte moved.
    pub intensity: f64,
    /// min(peak FLOP/s, intensity × peak BW), TFLOP/s.
    pub attainable_tflops: f64,
    pub achieved_tflops: f64,
    pub pct_of_attainable: f64,
    /// `memory` if the bandwidth roof is the lower one, else `math`.
    pub bound: &'static str,
}

pub fn place(run: &MatmulRun, peaks: &Peaks) -> Placement {
    let intensity = run.flops as f64 / run.bytes as f64;
    let mem_roof = intensity * peaks.read_gbps / 1e3;
    let attainable = mem_roof.min(peaks.fp32_tflops);
    let achieved = run.tflops();
    Placement {
        intensity,
        attainable_tflops: attainable,
        achieved_tflops: achieved,
        pct_of_attainable: 100.0 * achieved / attainable,
        bound: if mem_roof < peaks.fp32_tflops { "memory" } else { "math" },
    }
}
