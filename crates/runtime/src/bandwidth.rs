//! M2b: host↔device copy bandwidth over PCIe.
//!
//! Copies between a pinned host buffer (HOST_VISIBLE | HOST_COHERENT in system RAM; Vulkan
//! host-visible memory is already page-locked) and a device-local buffer, on the dedicated
//! transfer queue (copy engine) and on the compute queue for comparison. Each copy is
//! bracketed by GPU timestamps; wall-clock time (submit → fence) is reported too, since
//! that's what a paging scheduler actually pays.
//!
//! On a UMA iGPU there is no PCIe link, so the numbers there measure memcpy inside DRAM.

use anyhow::{ensure, Context, Result};
use ash::vk;
use std::time::Instant;

use crate::compute::ticks_to_ns;
use crate::device::DeviceContext;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    HostToDevice,
    DeviceToHost,
}

impl Direction {
    pub fn label(self) -> &'static str {
        match self {
            Direction::HostToDevice => "H2D",
            Direction::DeviceToHost => "D2H",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CopyResult {
    /// `"transfer"` (dedicated copy-engine family) or `"compute"`.
    pub queue: &'static str,
    pub queue_family: u32,
    pub direction: Direction,
    pub bytes: u64,
    pub runs: usize,
    /// GPU timestamps around the copy; `None` if the queue family has no timestamps.
    pub gpu_median_ns: Option<f64>,
    pub wall_median_ns: f64,
}

impl CopyResult {
    pub fn gpu_gbps(&self) -> Option<f64> {
        self.gpu_median_ns.map(|ns| self.bytes as f64 / ns)
    }
    pub fn wall_gbps(&self) -> f64 {
        self.bytes as f64 / self.wall_median_ns
    }
}

#[derive(Debug, Clone)]
pub struct BandwidthReport {
    pub host_memory_type: u32,
    pub device_memory_type: u32,
    /// Round-trip H2D → D2H reproduced the source bytes.
    pub roundtrip_ok: bool,
    pub results: Vec<CopyResult>,
}

pub fn run_copy_bandwidth(ctx: &DeviceContext, bytes: u64, runs: usize) -> Result<BandwidthReport> {
    ensure!(bytes > 0 && bytes % 4 == 0, "size must be a positive multiple of 4");
    ensure!(runs > 0, "runs must be > 0");
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;

    let host_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let src = RawBuffer::new(ctx, bytes, usage, host_flags, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
    let dst = RawBuffer::new(ctx, bytes, usage, host_flags, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
    let vram = RawBuffer::new(
        ctx,
        bytes,
        usage,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::HOST_VISIBLE,
    )?;

    // Non-trivial pattern so the round-trip check means something.
    {
        let words: &mut [u32] = bytemuck::cast_slice_mut(src.mapped_bytes_mut()?);
        for (i, w) in words.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(2_654_435_761);
        }
    }
    dst.mapped_bytes_mut()?.fill(0);

    let mut queues = Vec::new();
    if let Some(t) = ctx.transfer {
        queues.push(("transfer", t.queue, t.family, t.timestamp_valid_bits));
    }
    queues.push((
        "compute",
        ctx.compute_queue,
        ctx.compute_queue_family,
        ctx.timestamp_valid_bits,
    ));

    let mut results = Vec::new();
    for (name, queue, family, valid_bits) in queues {
        let copier = Copier::new(ctx, queue, family, valid_bits)?;
        for direction in [Direction::HostToDevice, Direction::DeviceToHost] {
            let (from, to) = match direction {
                Direction::HostToDevice => (&src, &vram),
                Direction::DeviceToHost => (&vram, &dst),
            };
            copier.copy(from.buffer, to.buffer, bytes)?; // warm-up
            let mut gpu = Vec::with_capacity(runs);
            let mut wall = Vec::with_capacity(runs);
            for _ in 0..runs {
                let (g, w) = copier.copy(from.buffer, to.buffer, bytes)?;
                if let Some(g) = g {
                    gpu.push(g);
                }
                wall.push(w);
            }
            results.push(CopyResult {
                queue: name,
                queue_family: family,
                direction,
                bytes,
                runs,
                gpu_median_ns: (!gpu.is_empty()).then(|| median(&mut gpu)),
                wall_median_ns: median(&mut wall),
            });
        }
    }

    let roundtrip_ok = src.mapped_bytes_mut()? == dst.mapped_bytes_mut()?;
    Ok(BandwidthReport {
        host_memory_type: src.memory_type,
        device_memory_type: vram.memory_type,
        roundtrip_ok,
        results,
    })
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Buffer with explicit memory-type choice: must have `want`, prefers types without `avoid`.
struct RawBuffer<'a> {
    ctx: &'a DeviceContext,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    memory_type: u32,
    mapped: *mut u8,
    size: u64,
}

impl<'a> RawBuffer<'a> {
    fn new(
        ctx: &'a DeviceContext,
        size: u64,
        usage: vk::BufferUsageFlags,
        want: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        let device = &ctx.device;
        // Both queues touch the same buffers, so share them across families rather than
        // doing ownership transfers (a probe doesn't care about the tiny CONCURRENT cost).
        let families: Vec<u32> = std::iter::once(ctx.compute_queue_family)
            .chain(ctx.transfer.map(|t| t.family))
            .collect();
        let mut info = vk::BufferCreateInfo::default().size(size).usage(usage);
        info = if families.len() > 1 {
            info.sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families)
        } else {
            info.sharing_mode(vk::SharingMode::EXCLUSIVE)
        };
        let buffer = unsafe { device.create_buffer(&info, None)? };
        let mut this = Self {
            ctx,
            buffer,
            memory: vk::DeviceMemory::null(),
            memory_type: 0,
            mapped: std::ptr::null_mut(),
            size,
        };
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let props = unsafe {
            ctx.instance
                .get_physical_device_memory_properties(ctx.physical_device)
        };
        let types = &props.memory_types[..props.memory_type_count as usize];
        let ok = |i: usize| req.memory_type_bits & (1 << i) != 0 && types[i].property_flags.contains(want);
        this.memory_type = (0..types.len())
            .find(|&i| ok(i) && !types[i].property_flags.intersects(avoid))
            .or_else(|| (0..types.len()).find(|&i| ok(i)))
            .with_context(|| format!("no memory type with {want:?}"))? as u32;
        this.memory = unsafe {
            device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(this.memory_type),
                    None,
                )
                .with_context(|| format!("allocate {size} bytes in memory type {}", this.memory_type))?
        };
        unsafe { device.bind_buffer_memory(buffer, this.memory, 0)? };
        if types[this.memory_type as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            this.mapped = unsafe {
                device
                    .map_memory(this.memory, 0, size, vk::MemoryMapFlags::empty())?
                    .cast()
            };
        }
        Ok(this)
    }

    #[allow(clippy::mut_from_ref)]
    fn mapped_bytes_mut(&self) -> Result<&mut [u8]> {
        ensure!(!self.mapped.is_null(), "buffer is not host-visible");
        Ok(unsafe { std::slice::from_raw_parts_mut(self.mapped, self.size as usize) })
    }
}

impl Drop for RawBuffer<'_> {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        unsafe {
            if !self.mapped.is_null() {
                device.unmap_memory(self.memory);
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
            }
            device.destroy_buffer(self.buffer, None);
        }
    }
}

/// Command buffer + fence + timestamp pair on one queue.
struct Copier<'a> {
    ctx: &'a DeviceContext,
    queue: vk::Queue,
    valid_bits: u32,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    queries: vk::QueryPool,
}

impl<'a> Copier<'a> {
    fn new(ctx: &'a DeviceContext, queue: vk::Queue, family: u32, valid_bits: u32) -> Result<Self> {
        let device = &ctx.device;
        let mut this = Self {
            ctx,
            queue,
            valid_bits,
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            queries: vk::QueryPool::null(),
        };
        unsafe {
            this.pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            this.cmd = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(this.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            this.fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            if valid_bits > 0 {
                this.queries = device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )?;
            }
        }
        Ok(this)
    }

    /// Returns `(gpu_ns, wall_ns)`.
    fn copy(&self, src: vk::Buffer, dst: vk::Buffer, bytes: u64) -> Result<(Option<f64>, f64)> {
        let device = &self.ctx.device;
        let cmd = self.cmd;
        let timed = self.queries != vk::QueryPool::null();
        unsafe {
            if timed {
                // Host reset (hostQueryReset): transfer-only queues can't record
                // vkCmdResetQueryPool. Safe here because the previous copy was waited on.
                device.reset_query_pool(self.queries, 0, 2);
            }
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            if timed {
                device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.queries, 0);
            }
            device.cmd_copy_buffer(cmd, src, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
            if timed {
                device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.queries, 1);
            }
            let to_host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
            device.end_command_buffer(cmd)?;

            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let start = Instant::now();
            device.queue_submit2(
                self.queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)],
                self.fence,
            )?;
            device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            let wall_ns = start.elapsed().as_nanos() as f64;
            device.reset_fences(&[self.fence])?;

            let gpu_ns = if timed {
                let mut stamps = [0u64; 2];
                device.get_query_pool_results(
                    self.queries,
                    0,
                    &mut stamps,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
                Some(ticks_to_ns(
                    stamps,
                    self.valid_bits,
                    self.ctx.properties.limits.timestamp_period,
                ))
            } else {
                None
            };
            Ok((gpu_ns, wall_ns))
        }
    }
}

impl Drop for Copier<'_> {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        unsafe {
            if self.queries != vk::QueryPool::null() {
                device.destroy_query_pool(self.queries, None);
            }
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}
