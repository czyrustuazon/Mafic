//! Executor primitives (M6/M7): pipelines without a baked-in descriptor set, a descriptor
//! arena, buffer ranges (bind a slice of a buffer, e.g. one KV-cache window), and a command
//! recorder that puts many dispatches + barriers + copies into one command buffer.
//!
//! The M7 graph executor builds every pipeline and descriptor set once, then records one
//! command buffer per token.

use anyhow::{ensure, Context, Result};
use ash::vk;

use crate::compute::{GpuBuffer, KernelDesc};
use crate::device::DeviceContext;

/// A bindable window of a buffer.
#[derive(Debug, Clone, Copy)]
pub struct BufferRange {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub range: u64,
}

pub trait AsRange {
    fn whole(&self) -> BufferRange;
    /// `[offset, offset + len)` of the buffer.
    fn slice(&self, offset: u64, len: u64) -> BufferRange;
}

impl<T: GpuBuffer + ?Sized> AsRange for T {
    fn whole(&self) -> BufferRange {
        BufferRange { buffer: self.handle(), offset: 0, range: self.size() }
    }
    fn slice(&self, offset: u64, len: u64) -> BufferRange {
        debug_assert!(offset + len <= self.size(), "slice past end of buffer");
        BufferRange { buffer: self.handle(), offset, range: len }
    }
}

/// Compute pipeline + layouts; descriptor sets come from a [`DescriptorArena`].
pub struct Pipeline<'a> {
    ctx: &'a DeviceContext,
    module: vk::ShaderModule,
    pub set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
    pub storage_buffers: u32,
    pub push_constant_bytes: u32,
    pub name: &'static str,
    pub spv_hash: &'static str,
}

impl<'a> Pipeline<'a> {
    pub fn new(ctx: &'a DeviceContext, desc: &KernelDesc) -> Result<Self> {
        let device = &ctx.device;
        if let Some(size) = desc.required_subgroup_size {
            crate::compute::check_required_subgroup_size(ctx, size, desc.workgroup_size_x)?;
        }
        crate::compute::check_portability(ctx, desc)?;
        let module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(desc.shader.words),
                None,
            )?
        };
        let mut this = Self {
            ctx,
            module,
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            storage_buffers: desc.storage_buffers,
            push_constant_bytes: desc.push_constant_bytes,
            name: desc.shader.name,
            spv_hash: desc.shader.spv_hash,
        };
        let bindings: Vec<_> = (0..desc.storage_buffers)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        this.set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?
        };
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(desc.push_constant_bytes)];
        let set_layouts = [this.set_layout];
        let mut layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        if desc.push_constant_bytes > 0 {
            layout_info = layout_info.push_constant_ranges(&push_ranges);
        }
        this.layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

        let spec_entries: Vec<_> = desc
            .spec_constants
            .iter()
            .enumerate()
            .map(|(i, &(id, _))| vk::SpecializationMapEntry {
                constant_id: id,
                offset: (i * 4) as u32,
                size: 4,
            })
            .collect();
        let spec_data: Vec<u32> = desc.spec_constants.iter().map(|&(_, v)| v).collect();
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&spec_entries)
            .data(bytemuck::cast_slice(&spec_data));
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(desc.required_subgroup_size.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&spec_info);
        if desc.required_subgroup_size.is_some() {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push_next(&mut required);
        }
        let flags = if ctx.pipeline_stats { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR } else { vk::PipelineCreateFlags::empty() };
        this.pipeline = unsafe {
            device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default().flags(flags).stage(stage).layout(this.layout)],
                    None,
                )
                .map_err(|(_, e)| e)
                .with_context(|| format!("create pipeline for {}", desc.shader.name))?[0]
        };
        if ctx.pipeline_stats {
            print_pipeline_stats(ctx, this.pipeline, desc);
        }
        Ok(this)
    }
}

/// Driver statistics of a pipeline's executables (MAFIC_PIPELINE_STATS=1), on stderr.
fn print_pipeline_stats(ctx: &DeviceContext, pipeline: vk::Pipeline, desc: &KernelDesc) {
    let ext = ash::khr::pipeline_executable_properties::Device::new(&ctx.instance, &ctx.device);
    let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
    let Ok(execs) = (unsafe { ext.get_pipeline_executable_properties(&info) }) else {
        return;
    };
    let spec: Vec<String> = desc.spec_constants.iter().map(|(id, v)| format!("{id}={v}")).collect();
    for i in 0..execs.len() as u32 {
        let ei = vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(i);
        let Ok(stats) = (unsafe { ext.get_pipeline_executable_statistics(&ei) }) else {
            continue;
        };
        let vals: Vec<String> = stats
            .iter()
            .map(|s| {
                let name = s.name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let v = unsafe {
                    match s.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => s.value.b32.to_string(),
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64.to_string(),
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64.to_string(),
                        _ => s.value.f64.to_string(),
                    }
                };
                format!("{name}={v}")
            })
            .collect();
        eprintln!("[pipeline] {} [{}]: {}", desc.shader.name, spec.join(" "), vals.join(", "));
    }
}

impl Drop for Pipeline<'_> {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_shader_module(self.module, None);
        }
    }
}

/// Pool of storage-buffer descriptor sets, grown in chunks. [`Self::reset`] recycles every
/// set at once (call it when no submitted work still uses them, e.g. once per token).
pub struct DescriptorArena<'a> {
    ctx: &'a DeviceContext,
    pools: Vec<vk::DescriptorPool>,
    /// Index of the pool currently handing out sets.
    current: usize,
    left_in_pool: u32,
}

const SETS_PER_POOL: u32 = 1024;
const MAX_BINDINGS_PER_SET: u32 = 12;

impl<'a> DescriptorArena<'a> {
    pub fn new(ctx: &'a DeviceContext) -> Self {
        Self { ctx, pools: Vec::new(), current: 0, left_in_pool: 0 }
    }

    /// Return every allocated set to its pool (pools are kept for reuse).
    pub fn reset(&mut self) -> Result<()> {
        for &p in &self.pools {
            unsafe {
                self.ctx
                    .device
                    .reset_descriptor_pool(p, vk::DescriptorPoolResetFlags::empty())?
            };
        }
        self.current = 0;
        self.left_in_pool = if self.pools.is_empty() { 0 } else { SETS_PER_POOL };
        Ok(())
    }

    /// Allocate a set for `pipeline` pointing binding i at `ranges[i]`.
    pub fn bind(&mut self, pipeline: &Pipeline, ranges: &[BufferRange]) -> Result<vk::DescriptorSet> {
        ensure!(
            ranges.len() as u32 == pipeline.storage_buffers,
            "{} expects {} buffers, got {}",
            pipeline.name,
            pipeline.storage_buffers,
            ranges.len()
        );
        ensure!(pipeline.storage_buffers <= MAX_BINDINGS_PER_SET, "too many bindings");
        let align = self.ctx.properties.limits.min_storage_buffer_offset_alignment;
        for r in ranges {
            ensure!(
                r.offset % align == 0,
                "{}: buffer offset {} not aligned to minStorageBufferOffsetAlignment {align}",
                pipeline.name,
                r.offset
            );
        }
        let device = &self.ctx.device;
        if self.left_in_pool == 0 {
            // Move to the next pool, creating it if this arena never needed it before.
            if !self.pools.is_empty() {
                self.current += 1;
            }
            if self.current >= self.pools.len() {
                let sizes = [vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: SETS_PER_POOL * MAX_BINDINGS_PER_SET,
                }];
                let pool = unsafe {
                    device.create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .max_sets(SETS_PER_POOL)
                            .pool_sizes(&sizes),
                        None,
                    )?
                };
                self.pools.push(pool);
                self.current = self.pools.len() - 1;
            }
            self.left_in_pool = SETS_PER_POOL;
        }
        let layouts = [pipeline.set_layout];
        let set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pools[self.current])
                    .set_layouts(&layouts),
            )?[0]
        };
        self.left_in_pool -= 1;
        let infos: Vec<_> = ranges
            .iter()
            .map(|r| vk::DescriptorBufferInfo::default().buffer(r.buffer).offset(r.offset).range(r.range))
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }
}

impl Drop for DescriptorArena<'_> {
    fn drop(&mut self) {
        for &p in &self.pools {
            unsafe { self.ctx.device.destroy_descriptor_pool(p, None) };
        }
    }
}

/// One primary command buffer on the compute queue: either re-recorded per submission
/// ([`Self::begin`] … [`Self::submit_wait`]) or recorded once and resubmitted
/// ([`Self::begin_reusable`] … [`Self::end`], then [`Self::resubmit_wait`] repeatedly).
pub struct Recorder<'a> {
    ctx: &'a DeviceContext,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    queries: vk::QueryPool,
    recording: bool,
    /// A finished command buffer is ready for (re)submission.
    recorded: bool,
    /// Recorded with ONE_TIME_SUBMIT: may be submitted once only.
    one_time: bool,
    /// Optional per-dispatch GPU timestamps ([`Self::enable_profiling`]).
    profile: Option<Profiler>,
    pub dispatches: usize,
    /// M12 segmented recording ([`Self::split`]): the first command buffer, extra ones
    /// reused across calls, how many extras the current recording used, and the semaphore
    /// wait the next submission must carry.
    primary: vk::CommandBuffer,
    extra: Vec<vk::CommandBuffer>,
    segments: usize,
    pending_wait: Option<(vk::Semaphore, u64)>,
}

struct Profiler {
    pool: vk::QueryPool,
    cap: u32,
    labels: Vec<String>,
}

impl<'a> Recorder<'a> {
    pub fn new(ctx: &'a DeviceContext) -> Result<Self> {
        let device = &ctx.device;
        let mut this = Self {
            ctx,
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            queries: vk::QueryPool::null(),
            recording: false,
            recorded: false,
            one_time: false,
            profile: None,
            dispatches: 0,
            primary: vk::CommandBuffer::null(),
            extra: Vec::new(),
            segments: 0,
            pending_wait: None,
        };
        unsafe {
            this.pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.compute_queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            this.cmd = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(this.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            this.primary = this.cmd;
            this.fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            if ctx.timestamp_valid_bits > 0 {
                this.queries = device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
                    None,
                )?;
            }
        }
        Ok(this)
    }

    pub fn begin(&mut self) -> Result<()> {
        self.begin_with(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
    }

    /// Write a GPU timestamp after every dispatch (up to `cap - 1` per submission); read
    /// them with [`Self::profile_results`]. Takes effect from the next `begin`.
    pub fn enable_profiling(&mut self, cap: u32) -> Result<()> {
        ensure!(self.ctx.timestamp_valid_bits > 0, "no timestamp support");
        let pool = unsafe {
            self.ctx.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(cap),
                None,
            )?
        };
        if let Some(old) = self.profile.replace(Profiler { pool, cap, labels: Vec::new() }) {
            unsafe { self.ctx.device.destroy_query_pool(old.pool, None) };
        }
        Ok(())
    }

    /// (label, GPU ns) per dispatch of the last submission: time from the previous
    /// timestamp to the one after this dispatch. Label = pipeline name + grid.
    pub fn profile_results(&self) -> Result<Vec<(String, f64)>> {
        let p = self.profile.as_ref().context("profiling not enabled")?;
        let mut stamps = vec![0u64; p.labels.len() + 1];
        unsafe {
            self.ctx.device.get_query_pool_results(
                p.pool,
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?
        };
        let (bits, period) = (self.ctx.timestamp_valid_bits, self.ctx.properties.limits.timestamp_period);
        Ok(p.labels
            .iter()
            .enumerate()
            .map(|(i, l)| (l.clone(), crate::compute::ticks_to_ns([stamps[i], stamps[i + 1]], bits, period)))
            .collect())
    }

    /// Start a command buffer that may be submitted many times (finish with [`Self::end`]).
    pub fn begin_reusable(&mut self) -> Result<()> {
        self.begin_with(vk::CommandBufferUsageFlags::empty())
    }

    fn begin_with(&mut self, flags: vk::CommandBufferUsageFlags) -> Result<()> {
        ensure!(!self.recording, "already recording");
        self.recorded = false;
        self.one_time = flags.contains(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // Earlier segments of the previous recording finished before its final fence.
        self.cmd = self.primary;
        self.segments = 0;
        self.pending_wait = None;
        let device = &self.ctx.device;
        unsafe {
            device.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default().flags(flags),
            )?;
            if self.queries != vk::QueryPool::null() {
                device.cmd_reset_query_pool(self.cmd, self.queries, 0, 2);
                device.cmd_write_timestamp2(self.cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.queries, 0);
            }
            if let Some(p) = self.profile.as_mut() {
                device.cmd_reset_query_pool(self.cmd, p.pool, 0, p.cap);
                device.cmd_write_timestamp2(self.cmd, vk::PipelineStageFlags2::ALL_COMMANDS, p.pool, 0);
                p.labels.clear();
            }
        }
        self.recording = true;
        self.dispatches = 0;
        Ok(())
    }

    pub fn dispatch(
        &mut self,
        pipeline: &Pipeline,
        set: vk::DescriptorSet,
        groups: [u32; 3],
        push: &[u8],
    ) -> Result<()> {
        ensure!(self.recording, "not recording");
        ensure!(
            push.len() as u32 == pipeline.push_constant_bytes,
            "{}: push constants want {} bytes, got {}",
            pipeline.name,
            pipeline.push_constant_bytes,
            push.len()
        );
        let limits = self.ctx.properties.limits.max_compute_work_group_count;
        ensure!(
            groups.iter().zip(limits).all(|(&g, l)| g <= l) && groups.iter().all(|&g| g > 0),
            "{}: dispatch {groups:?} outside 1..={limits:?}",
            pipeline.name
        );
        let device = &self.ctx.device;
        unsafe {
            device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            device.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline.layout, 0, &[set], &[]);
            if !push.is_empty() {
                device.cmd_push_constants(self.cmd, pipeline.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            device.cmd_dispatch(self.cmd, groups[0], groups[1], groups[2]);
            if let Some(p) = self.profile.as_mut() {
                let i = p.labels.len() as u32 + 1;
                if i < p.cap {
                    device.cmd_write_timestamp2(self.cmd, vk::PipelineStageFlags2::ALL_COMMANDS, p.pool, i);
                    p.labels.push(format!("{} {:?}", pipeline.name, groups));
                }
            }
        }
        self.dispatches += 1;
        Ok(())
    }

    /// Full memory barrier between compute/transfer work: everything recorded before is
    /// visible to everything recorded after. Coarse on purpose (correctness first).
    pub fn barrier(&mut self) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::COPY)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::TRANSFER_READ
                    | vk::AccessFlags2::TRANSFER_WRITE,
            )];
        unsafe {
            self.ctx
                .device
                .cmd_pipeline_barrier2(self.cmd, &vk::DependencyInfo::default().memory_barriers(&b))
        };
    }

    pub fn copy(&mut self, src: BufferRange, dst: BufferRange, size: u64) {
        unsafe {
            self.ctx.device.cmd_copy_buffer(
                self.cmd,
                src.buffer,
                dst.buffer,
                &[vk::BufferCopy { src_offset: src.offset, dst_offset: dst.offset, size }],
            )
        };
    }

    /// Fill a range with a repeated u32 (offset and size multiples of 4).
    pub fn fill(&mut self, dst: BufferRange, value: u32) {
        unsafe { self.ctx.device.cmd_fill_buffer(self.cmd, dst.buffer, dst.offset, dst.range, value) };
    }

    /// End, submit, wait. Returns GPU ns between begin and end (if timestamps exist).
    pub fn submit_wait(&mut self) -> Result<Option<f64>> {
        self.end()?;
        self.resubmit_wait()
    }

    /// Finish recording (end timestamp + device→host barrier) without submitting.
    pub fn end(&mut self) -> Result<()> {
        ensure!(self.recording, "not recording");
        let device = &self.ctx.device;
        unsafe {
            if self.queries != vk::QueryPool::null() {
                device.cmd_write_timestamp2(self.cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.queries, 1);
            }
            let to_host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ)];
            device.cmd_pipeline_barrier2(self.cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
            device.end_command_buffer(self.cmd)?;
        }
        self.recording = false;
        self.recorded = true;
        Ok(())
    }

    /// M12: end the current segment and submit it now, signalling timeline `signal` when it
    /// completes; keep recording into a fresh command buffer whose submission will first wait
    /// for timeline `wait_next` (e.g. a copy-queue value). One-time recordings only. Work in
    /// the new segment is ordered after the old one by a [`Self::barrier`] (same queue).
    pub fn split(&mut self, signal: (vk::Semaphore, u64), wait_next: (vk::Semaphore, u64)) -> Result<()> {
        self.next_segment(Some(signal), Some(wait_next))
    }

    /// Submit what is recorded so far without waiting and keep recording into a fresh
    /// command buffer (one-time recordings only). Splits long work (a prefill chunk) into
    /// several submissions so none outlasts the OS GPU timeout (Windows TDR: 2 s) on slow
    /// GPUs. Ordering: same queue, and the new segment starts with a [`Self::barrier`].
    pub fn flush(&mut self) -> Result<()> {
        self.next_segment(None, None)
    }

    fn next_segment(&mut self, signal: Option<(vk::Semaphore, u64)>, wait_next: Option<(vk::Semaphore, u64)>) -> Result<()> {
        ensure!(self.recording && self.one_time, "split / flush need a one-time recording in progress");
        let device = &self.ctx.device;
        unsafe { device.end_command_buffer(self.cmd)? };
        submit_cmd(self.ctx, self.ctx.compute_queue, self.cmd, self.pending_wait.take(), signal, vk::Fence::null())?;
        self.pending_wait = wait_next;
        if self.segments == self.extra.len() {
            let cb = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )?[0]
            };
            self.extra.push(cb);
        }
        self.cmd = self.extra[self.segments];
        self.segments += 1;
        unsafe {
            device.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        self.barrier();
        Ok(())
    }

    /// Submit the finished command buffer and wait. Returns GPU ns (if timestamps exist).
    pub fn resubmit_wait(&mut self) -> Result<Option<f64>> {
        ensure!(self.recorded, "nothing recorded");
        if self.one_time {
            self.recorded = false;
        }
        let device = &self.ctx.device;
        submit_cmd(self.ctx, self.ctx.compute_queue, self.cmd, self.pending_wait.take(), None, self.fence)?;
        unsafe {
            device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            device.reset_fences(&[self.fence])?;
            if self.queries == vk::QueryPool::null() {
                return Ok(None);
            }
            let mut stamps = [0u64; 2];
            device.get_query_pool_results(
                self.queries,
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            Ok(Some(crate::compute::ticks_to_ns(
                stamps,
                self.ctx.timestamp_valid_bits,
                self.ctx.properties.limits.timestamp_period,
            )))
        }
    }
}

impl Drop for Recorder<'_> {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        unsafe {
            if self.queries != vk::QueryPool::null() {
                device.destroy_query_pool(self.queries, None);
            }
            if let Some(p) = &self.profile {
                device.destroy_query_pool(p.pool, None);
            }
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}


/// Submit one command buffer, optionally waiting for / signalling a timeline semaphore value
/// (all stages: the copy/compute hand-offs are whole-segment granularity).
fn submit_cmd(
    ctx: &DeviceContext,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
    wait: Option<(vk::Semaphore, u64)>,
    signal: Option<(vk::Semaphore, u64)>,
    fence: vk::Fence,
) -> Result<()> {
    let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
    let waits: Vec<_> = wait
        .map(|(s, v)| {
            vk::SemaphoreSubmitInfo::default().semaphore(s).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        })
        .into_iter()
        .collect();
    let signals: Vec<_> = signal
        .map(|(s, v)| {
            vk::SemaphoreSubmitInfo::default().semaphore(s).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        })
        .into_iter()
        .collect();
    let info = vk::SubmitInfo2::default()
        .command_buffer_infos(&cmds)
        .wait_semaphore_infos(&waits)
        .signal_semaphore_infos(&signals);
    unsafe { ctx.device.queue_submit2(queue, &[info], fence)? };
    Ok(())
}

/// A timeline semaphore (Vulkan 1.2) with its last value handed out.
pub struct Timeline<'a> {
    ctx: &'a DeviceContext,
    pub sem: vk::Semaphore,
    /// Highest value submitted for signalling so far.
    pub value: u64,
}

impl<'a> Timeline<'a> {
    pub fn new(ctx: &'a DeviceContext) -> Result<Self> {
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let sem = unsafe { ctx.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)? };
        Ok(Self { ctx, sem, value: 0 })
    }

    /// Block the host until the semaphore reaches `value`.
    pub fn wait(&self, value: u64) -> Result<()> {
        let (sems, vals) = ([self.sem], [value]);
        unsafe {
            self.ctx
                .device
                .wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), u64::MAX)?
        };
        Ok(())
    }

    /// The value the semaphore has reached (non-blocking).
    pub fn reached(&self) -> Result<u64> {
        Ok(unsafe { self.ctx.device.get_semaphore_counter_value(self.sem)? })
    }
}

impl Drop for Timeline<'_> {
    fn drop(&mut self) {
        unsafe { self.ctx.device.destroy_semaphore(self.sem, None) };
    }
}

/// M12: copies on the dedicated transfer queue (the copy engine: ~23.5 GB/s H2D on the 4090
/// vs ~8–12 GB/s for copies on the compute queue). Each [`Self::submit`] is one batch of
/// regions that may wait for another queue's timeline value and signals this queue's
/// [`Timeline`] with the returned value. Buffers it touches must be shared (CONCURRENT)
/// with the compute queue family.
pub struct CopyQueue<'a> {
    ctx: &'a DeviceContext,
    queue: vk::Queue,
    pool: vk::CommandPool,
    /// Command buffers and the timeline value each one's last submission signals (reusable
    /// once the timeline reached it).
    cmds: Vec<(vk::CommandBuffer, u64)>,
    pub timeline: Timeline<'a>,
}

impl<'a> CopyQueue<'a> {
    /// `None` when the device has no dedicated transfer queue family.
    pub fn new(ctx: &'a DeviceContext) -> Result<Option<Self>> {
        let Some(t) = ctx.transfer else { return Ok(None) };
        let pool = unsafe {
            ctx.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(t.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        Ok(Some(Self { ctx, queue: t.queue, pool, cmds: Vec::new(), timeline: Timeline::new(ctx)? }))
    }

    /// Whether every submitted copy has finished (non-blocking).
    pub fn idle(&self) -> Result<bool> {
        Ok(self.timeline.reached()? >= self.timeline.value)
    }

    /// Copy `regions` (src, dst, bytes) after `wait` (another queue's timeline value);
    /// returns the value this queue's timeline reaches when the copies are done. Never
    /// blocks: copies still in flight keep their command buffers and a new one is allocated
    /// when none is free (M13 async expert swaps overlap later forward calls).
    pub fn submit(&mut self, regions: &[(BufferRange, BufferRange, u64)], wait: Option<(vk::Semaphore, u64)>) -> Result<u64> {
        let device = &self.ctx.device;
        let reached = self.timeline.reached()?;
        let idx = match self.cmds.iter().position(|&(_, v)| v <= reached) {
            Some(i) => i,
            None => {
                let cb = unsafe {
                    device.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(self.pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )?[0]
                };
                self.cmds.push((cb, 0));
                self.cmds.len() - 1
            }
        };
        let cmd = self.cmds[idx].0;
        self.cmds[idx].1 = self.timeline.value + 1;
        unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for &(src, dst, len) in regions {
                ensure!(len <= src.range && len <= dst.range, "copy of {len} bytes overruns a range");
                device.cmd_copy_buffer(
                    cmd,
                    src.buffer,
                    dst.buffer,
                    &[vk::BufferCopy { src_offset: src.offset, dst_offset: dst.offset, size: len }],
                );
            }
            device.end_command_buffer(cmd)?;
        }
        self.timeline.value += 1;
        let v = self.timeline.value;
        submit_cmd(self.ctx, self.queue, cmd, wait, Some((self.timeline.sem, v)), vk::Fence::null())?;
        Ok(v)
    }
}

impl Drop for CopyQueue<'_> {
    fn drop(&mut self) {
        // Wait for outstanding copies before freeing their command buffers.
        let _ = self.timeline.wait(self.timeline.value);
        unsafe { self.ctx.device.destroy_command_pool(self.pool, None) };
    }
}
