//! Reusable compute plumbing (M3+): RAII buffers, pipelines with specialization constants
//! and a required subgroup size, and a submitter that brackets a dispatch with GPU
//! timestamps.
//!
//! Every object borrows the `DeviceContext`, so it cannot outlive the device, and `Drop`
//! releases it on all paths, early-return errors included.

use anyhow::{bail, ensure, Context, Result};
use ash::vk;
use bytemuck::Pod;

use crate::device::DeviceContext;
use crate::memory::MemClass;
use crate::spv::EmbeddedShader;

// ---------------------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------------------

/// Host-visible, host-coherent storage buffer, persistently mapped.
///
/// Fine for tests and for unified-memory GPUs; discrete-GPU hot paths get device-local
/// buffers + staging once the allocator lands (M4+/M10).
pub struct HostBuffer<'a> {
    ctx: &'a DeviceContext,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    pub size: u64,
    /// Host-visible memory in a device-local heap (ReBAR window) counts against the VRAM
    /// budget as staging.
    reserved: Option<(MemClass, u64)>,
    /// Bytes of pinned system memory (reported, not budgeted).
    pinned: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HostKind {
    Upload,
    Readback,
    Pinned,
}

impl<'a> HostBuffer<'a> {
    pub fn new(ctx: &'a DeviceContext, size: u64) -> Result<Self> {
        Self::with_kind(ctx, size, HostKind::Upload)
    }

    /// A buffer the CPU reads after the GPU writes it (logits, debug captures): prefers
    /// HOST_CACHED system memory. The default host-visible type can be uncached /
    /// write-combined (or BAR VRAM), where CPU reads run at a few hundred MB/s.
    pub fn readback(ctx: &'a DeviceContext, size: u64) -> Result<Self> {
        let mut b = Self::with_kind(ctx, size, HostKind::Readback)?;
        b.bytes_mut().fill(0);
        Ok(b)
    }

    /// M11: pinned system memory the GPU reads over PCIe (streamed weights): always outside
    /// the VRAM heaps (never the ReBAR window), so it does not count against the VRAM budget.
    pub fn pinned(ctx: &'a DeviceContext, size: u64) -> Result<Self> {
        Self::with_kind(ctx, size, HostKind::Pinned)
    }

    fn with_kind(ctx: &'a DeviceContext, size: u64, kind: HostKind) -> Result<Self> {
        ensure!(size > 0, "zero-sized buffer");
        check_alloc_size(ctx, size)?;
        let device = &ctx.device;
        // Pinned (streamed-weight) buffers are read by the copy engine and the compute queue.
        let share = sharing(ctx, kind == HostKind::Pinned);
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                    )
                    .sharing_mode(share.0)
                    .queue_family_indices(&share.1),
                None,
            )?
        };
        // From here on, `Drop` handles cleanup; build a partial value early.
        let mut this = Self {
            ctx,
            buffer,
            memory: vk::DeviceMemory::null(),
            mapped: std::ptr::null_mut(),
            size,
            reserved: None,
            pinned: 0,
        };

        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let base = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let type_index = match kind {
            HostKind::Readback => find_memory_type_avoiding(
                ctx,
                req.memory_type_bits,
                base | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|_| find_memory_type(ctx, req.memory_type_bits, base))?,
            HostKind::Pinned => {
                let t = find_memory_type_avoiding(ctx, req.memory_type_bits, base, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                ensure!(!ctx.memory_type_is_device_local(t), "no host-visible system-memory type for pinned buffers");
                ctx.memory.add_pinned(req.size);
                this.pinned = req.size;
                t
            }
            HostKind::Upload => find_memory_type(ctx, req.memory_type_bits, base)?,
        };
        if ctx.memory_type_is_device_local(type_index) {
            ctx.memory.reserve(MemClass::Staging, req.size, "host-visible VRAM (ReBAR) buffer")?;
            this.reserved = Some((MemClass::Staging, req.size));
        }
        this.memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(type_index),
                None,
            )?
        };
        unsafe {
            device.bind_buffer_memory(buffer, this.memory, 0)?;
            this.mapped = device
                .map_memory(this.memory, 0, size, vk::MemoryMapFlags::empty())?
                .cast();
        }
        Ok(this)
    }

    pub fn from_slice<T: Pod>(ctx: &'a DeviceContext, data: &[T]) -> Result<Self> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let mut buf = Self::new(ctx, bytes.len() as u64)?;
        buf.bytes_mut().copy_from_slice(bytes);
        Ok(buf)
    }

    pub fn zeroed(ctx: &'a DeviceContext, size: u64) -> Result<Self> {
        let mut buf = Self::new(ctx, size)?;
        buf.bytes_mut().fill(0);
        Ok(buf)
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.mapped, self.size as usize) }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.mapped, self.size as usize) }
    }

    /// Mapped memory is at least `minMemoryMapAlignment` (≥ 64) aligned, so any Pod
    /// element type up to that alignment is fine.
    pub fn as_slice<T: Pod>(&self) -> &[T] {
        bytemuck::cast_slice(self.bytes())
    }
}

impl Drop for HostBuffer<'_> {
    fn drop(&mut self) {
        if self.pinned > 0 {
            self.ctx.memory.sub_pinned(self.pinned);
        }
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
        if let Some((class, bytes)) = self.reserved.take() {
            self.ctx.memory.release(class, bytes);
        }
    }
}

/// Anything a kernel can bind as a storage buffer.
pub trait GpuBuffer {
    fn handle(&self) -> vk::Buffer;
    fn size(&self) -> u64;
}

impl GpuBuffer for HostBuffer<'_> {
    fn handle(&self) -> vk::Buffer {
        self.buffer
    }
    fn size(&self) -> u64 {
        self.size
    }
}

/// Device-local storage buffer (VRAM on a discrete GPU). Not mappable: fill it with
/// [`Submitter::upload`] and read it with [`Submitter::download`].
pub struct DeviceBuffer<'a> {
    ctx: &'a DeviceContext,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    /// Bytes reserved against the VRAM budget (released on drop).
    reserved: Option<(MemClass, u64)>,
}

impl<'a> DeviceBuffer<'a> {
    pub fn new(ctx: &'a DeviceContext, size: u64) -> Result<Self> {
        Self::new_class(ctx, size, MemClass::Other)
    }

    /// Allocate device-local memory accounted as `class` against the VRAM budget (M10).
    pub fn new_class(ctx: &'a DeviceContext, size: u64, class: MemClass) -> Result<Self> {
        Self::create(ctx, size, class, false)
    }

    /// Like [`Self::new_class`] but usable by both the compute and the transfer queue
    /// without ownership transfers (M12 streamed-expert slots).
    pub fn new_shared(ctx: &'a DeviceContext, size: u64, class: MemClass) -> Result<Self> {
        Self::create(ctx, size, class, true)
    }

    fn create(ctx: &'a DeviceContext, size: u64, class: MemClass, concurrent: bool) -> Result<Self> {
        let share = sharing(ctx, concurrent);
        ensure!(size > 0, "zero-sized buffer");
        check_alloc_size(ctx, size)?;
        let device = &ctx.device;
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                    )
                    .sharing_mode(share.0)
                    .queue_family_indices(&share.1),
                None,
            )?
        };
        let mut this = Self {
            ctx,
            buffer,
            memory: vk::DeviceMemory::null(),
            size,
            reserved: None,
        };
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        // Prefer plain VRAM over the ReBAR (host-visible) window; UMA devices only have
        // host-visible device-local types, which is fine.
        let type_index = find_memory_type_avoiding(
            ctx,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
        )?;
        ctx.memory.reserve(class, req.size, &format!("{} buffer", class.label()))?;
        this.reserved = Some((class, req.size));
        this.memory = unsafe {
            device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(type_index),
                    None,
                )
                .with_context(|| format!("allocate {size} bytes of device-local memory"))?
        };
        unsafe { device.bind_buffer_memory(buffer, this.memory, 0)? };
        Ok(this)
    }
}

impl GpuBuffer for DeviceBuffer<'_> {
    fn handle(&self) -> vk::Buffer {
        self.buffer
    }
    fn size(&self) -> u64 {
        self.size
    }
}

impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        unsafe {
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
            }
            device.destroy_buffer(self.buffer, None);
        }
        if let Some((class, bytes)) = self.reserved.take() {
            self.ctx.memory.release(class, bytes);
        }
    }
}

/// First memory type with `wanted`, preferring ones without `avoid`.
pub(crate) fn find_memory_type_avoiding(
    ctx: &DeviceContext,
    type_bits: u32,
    wanted: vk::MemoryPropertyFlags,
    avoid: vk::MemoryPropertyFlags,
) -> Result<u32> {
    let props = unsafe {
        ctx.instance
            .get_physical_device_memory_properties(ctx.physical_device)
    };
    let ok = |i: u32| {
        type_bits & (1 << i) != 0
            && props.memory_types[i as usize].property_flags.contains(wanted)
    };
    (0..props.memory_type_count)
        .find(|&i| ok(i) && !props.memory_types[i as usize].property_flags.intersects(avoid))
        .or_else(|| (0..props.memory_type_count).find(|&i| ok(i)))
        .with_context(|| format!("no memory type with {wanted:?}"))
}

fn find_memory_type(
    ctx: &DeviceContext,
    type_bits: u32,
    wanted: vk::MemoryPropertyFlags,
) -> Result<u32> {
    let props = unsafe {
        ctx.instance
            .get_physical_device_memory_properties(ctx.physical_device)
    };
    (0..props.memory_type_count)
        .find(|&i| {
            type_bits & (1 << i) != 0
                && props.memory_types[i as usize].property_flags.contains(wanted)
        })
        .with_context(|| format!("no memory type with {wanted:?}"))
}

// ---------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------

/// What a compute pipeline needs. All tunables go through specialization constants, so
/// retuning creates a new pipeline from the same SPIR-V.
pub struct KernelDesc<'s> {
    pub shader: &'static EmbeddedShader,
    /// Storage buffers at set 0, bindings `0..storage_buffers`.
    pub storage_buffers: u32,
    pub push_constant_bytes: u32,
    /// `(constant_id, value)`; all spec constants are 32-bit.
    pub spec_constants: &'s [(u32, u32)],
    /// Pins `gl_SubgroupSize` (with full subgroups). Workgroup X size must be a multiple.
    pub required_subgroup_size: Option<u32>,
    /// Workgroup X size, used to validate `required_subgroup_size`.
    pub workgroup_size_x: u32,
}

pub struct ComputeKernel<'a> {
    ctx: &'a DeviceContext,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    pub set: vk::DescriptorSet,
    storage_buffers: u32,
    push_constant_bytes: u32,
    pub spv_hash: &'static str,
}

impl<'a> ComputeKernel<'a> {
    pub fn new(ctx: &'a DeviceContext, desc: &KernelDesc) -> Result<Self> {
        let device = &ctx.device;
        if let Some(size) = desc.required_subgroup_size {
            check_required_subgroup_size(ctx, size, desc.workgroup_size_x)?;
        }
        check_portability(ctx, desc)?;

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
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            storage_buffers: desc.storage_buffers,
            push_constant_bytes: desc.push_constant_bytes,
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

        this.pipeline = unsafe {
            device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(this.layout)],
                    None,
                )
                .map_err(|(_, e)| e)
                .with_context(|| format!("create pipeline for {}", desc.shader.name))?[0]
        };

        if desc.storage_buffers > 0 {
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: desc.storage_buffers,
            }];
            this.pool = unsafe {
                device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )?
            };
            this.set = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(this.pool)
                        .set_layouts(&set_layouts),
                )?[0]
            };
        }
        Ok(this)
    }

    /// Point bindings `0..n` at `buffers` (whole range each).
    pub fn bind(&self, buffers: &[&dyn GpuBuffer]) -> Result<()> {
        ensure!(
            buffers.len() as u32 == self.storage_buffers,
            "kernel expects {} buffers, got {}",
            self.storage_buffers,
            buffers.len()
        );
        let infos: Vec<_> = buffers
            .iter()
            .map(|b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b.handle())
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        Ok(())
    }
}

impl Drop for ComputeKernel<'_> {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_shader_module(self.module, None);
        }
    }
}

/// One allocation must fit `maxMemoryAllocationSize` / `maxBufferSize` (2 GiB on the
/// Radeon 680M); beyond it drivers fail the allocation or, worse, succeed with a truncated
/// range.
fn check_alloc_size(ctx: &DeviceContext, size: u64) -> Result<()> {
    let max = ctx.max_memory_allocation_size();
    ensure!(
        size <= max,
        "buffer of {} exceeds this device's largest allocation ({}); the tensor or scratch buffer needs splitting",
        crate::memory::fmt_bytes(size),
        crate::memory::fmt_bytes(max)
    );
    Ok(())
}

/// Bytes of shared (workgroup) memory `shader` needs with specialization constants `spec`.
pub fn shared_memory_bytes(shader: &crate::spv::EmbeddedShader, spec: &[(u32, u32)]) -> Result<u64> {
    crate::spv_reflect::reflect(shader.words)?
        .workgroup_bytes(spec)
        .with_context(|| format!("reflect {}", shader.name))
}

/// Checks that hold on the development GPU but not necessarily elsewhere (M16): the
/// shader's shared memory with these spec constants fits the device, and a shader using
/// subgroup operations pins its subgroup size (AMD defaults to wave64).
pub(crate) fn check_portability(ctx: &DeviceContext, desc: &KernelDesc) -> Result<()> {
    let r = crate::spv_reflect::reflect(desc.shader.words).with_context(|| format!("reflect {}", desc.shader.name))?;
    let spec_text = || desc.spec_constants.iter().map(|(i, v)| format!("{i}={v}")).collect::<Vec<_>>().join(" ");
    let bytes = r.workgroup_bytes(desc.spec_constants).with_context(|| format!("reflect {}", desc.shader.name))?;
    let limit = ctx.max_shared_memory();
    ensure!(
        bytes <= u64::from(limit),
        "{} [{}] needs {bytes} bytes of shared memory; this device allows {limit}",
        desc.shader.name,
        spec_text()
    );
    ensure!(
        !r.uses_subgroups || desc.required_subgroup_size.is_some(),
        "{} uses subgroup operations but doesn't pin requiredSubgroupSize (AMD defaults to wave64)",
        desc.shader.name
    );
    Ok(())
}

pub(crate) fn check_required_subgroup_size(ctx: &DeviceContext, size: u32, wg_x: u32) -> Result<()> {
    let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
    unsafe {
        ctx.instance
            .get_physical_device_properties2(ctx.physical_device, &mut p2)
    };
    if !(p13.min_subgroup_size..=p13.max_subgroup_size).contains(&size) {
        bail!(
            "requiredSubgroupSize {size} outside device range {}..={}",
            p13.min_subgroup_size,
            p13.max_subgroup_size
        );
    }
    if !p13
        .required_subgroup_size_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
    {
        bail!("device can't pin subgroup size for compute shaders");
    }
    ensure!(
        wg_x > 0 && wg_x % size == 0,
        "workgroup size {wg_x} must be a multiple of the subgroup size {size} (full subgroups)"
    );
    ensure!(
        wg_x / size <= p13.max_compute_workgroup_subgroups,
        "workgroup size {wg_x} exceeds maxComputeWorkgroupSubgroups={} at subgroup {size}",
        p13.max_compute_workgroup_subgroups
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------
// Submission + GPU timestamps
// ---------------------------------------------------------------------------------------

/// One reusable command buffer + fence + 2-slot timestamp query pool on the compute queue.
pub struct Submitter<'a> {
    ctx: &'a DeviceContext,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    queries: vk::QueryPool,
}

impl<'a> Submitter<'a> {
    pub fn new(ctx: &'a DeviceContext) -> Result<Self> {
        ensure!(
            ctx.timestamp_valid_bits > 0,
            "compute queue family {} has no timestamp support",
            ctx.compute_queue_family
        );
        let device = &ctx.device;
        let mut this = Self {
            ctx,
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            queries: vk::QueryPool::null(),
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
            this.fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            this.queries = device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )?;
        }
        Ok(this)
    }

    /// Record, submit and wait for one dispatch. Returns GPU time in nanoseconds between
    /// timestamps written before and after the dispatch. Shader writes are made visible to
    /// the host before this returns.
    pub fn dispatch_timed(
        &self,
        kernel: &ComputeKernel,
        groups: [u32; 3],
        push_constants: &[u8],
    ) -> Result<f64> {
        ensure!(
            push_constants.len() as u32 == kernel.push_constant_bytes,
            "push constants: kernel wants {} bytes, got {}",
            kernel.push_constant_bytes,
            push_constants.len()
        );
        let device = &self.ctx.device;
        let cmd = self.cmd;
        unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            device.cmd_reset_query_pool(cmd, self.queries, 0, 2);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
            if kernel.set != vk::DescriptorSet::null() {
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    kernel.layout,
                    0,
                    &[kernel.set],
                    &[],
                );
            }
            if !push_constants.is_empty() {
                device.cmd_push_constants(
                    cmd,
                    kernel.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }
            device.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                self.queries,
                0,
            );
            device.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
            device.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                self.queries,
                1,
            );
            // Make shader writes visible to the host and to later submissions (download
            // copies, the next dispatch).
            let to_host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS,
                )
                .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ)];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&to_host),
            );
            device.end_command_buffer(cmd)?;

            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            device.queue_submit2(
                self.ctx.compute_queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)],
                self.fence,
            )?;
            device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            device.reset_fences(&[self.fence])?;

            let mut stamps = [0u64; 2];
            device.get_query_pool_results(
                self.queries,
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            Ok(ticks_to_ns(
                stamps,
                self.ctx.timestamp_valid_bits,
                self.ctx.properties.limits.timestamp_period,
            ))
        }
    }
}

impl<'a> Submitter<'a> {
    /// Record `record` into the command buffer, submit it, and wait.
    fn run_once(&self, record: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        let device = &self.ctx.device;
        let cmd = self.cmd;
        unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            record(device, cmd);
            device.end_command_buffer(cmd)?;
            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            device.queue_submit2(
                self.ctx.compute_queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)],
                self.fence,
            )?;
            device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            device.reset_fences(&[self.fence])?;
        }
        Ok(())
    }

    /// Copy `data` into the start of `dst` through a temporary host-visible staging buffer.
    /// Later compute dispatches see the data.
    pub fn upload(&self, dst: &dyn GpuBuffer, data: &[u8]) -> Result<()> {
        self.upload_at(dst, 0, data)
    }

    /// Like [`Self::upload`], writing at byte `offset` of `dst` (fill big buffers in chunks).
    pub fn upload_at(&self, dst: &dyn GpuBuffer, offset: u64, data: &[u8]) -> Result<()> {
        ensure!(
            offset + data.len() as u64 <= dst.size(),
            "upload of {} bytes at offset {offset} into a {}-byte buffer",
            data.len(),
            dst.size()
        );
        if data.is_empty() {
            return Ok(());
        }
        let mut staging = HostBuffer::new(self.ctx, data.len() as u64)?;
        staging.bytes_mut().copy_from_slice(data);
        let (src, dst, size) = (staging.buffer, dst.handle(), data.len() as u64);
        self.run_once(|device, cmd| unsafe {
            device.cmd_copy_buffer(cmd, src, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: offset, size }]);
            let to_shader = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_shader));
        })
    }

    /// Read the whole of `src` back to the host through a staging buffer.
    pub fn download(&self, src: &dyn GpuBuffer) -> Result<Vec<u8>> {
        let staging = HostBuffer::new(self.ctx, src.size())?;
        let (from, to, size) = (src.handle(), staging.buffer, src.size());
        self.run_once(|device, cmd| unsafe {
            let from_shader = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&from_shader));
            device.cmd_copy_buffer(cmd, from, to, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size }]);
            let to_host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
        })?;
        Ok(staging.bytes().to_vec())
    }
}

impl Drop for Submitter<'_> {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        unsafe {
            // Nothing is in flight: dispatch_timed always waits on the fence.
            device.destroy_query_pool(self.queries, None);
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

/// Convert a start/end timestamp pair to ns, honouring `timestampValidBits` wraparound.
pub fn ticks_to_ns(stamps: [u64; 2], valid_bits: u32, period_ns: f32) -> f64 {
    let mask = if valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    };
    let delta = (stamps[1] & mask).wrapping_sub(stamps[0] & mask) & mask;
    delta as f64 * period_ns as f64
}

#[cfg(test)]
mod tests {
    use super::ticks_to_ns;

    #[test]
    fn timestamps_scale_by_period() {
        assert_eq!(ticks_to_ns([100, 350], 64, 10.0), 2500.0);
    }

    #[test]
    fn timestamps_wrap_within_valid_bits() {
        // 36-bit counter wrapping from near-max to 5.
        let max = (1u64 << 36) - 1;
        assert_eq!(ticks_to_ns([max - 4, 5], 36, 1.0), 10.0);
    }
}

/// Sharing mode for a buffer: CONCURRENT between the compute and (distinct) transfer queue
/// families when `concurrent`, else EXCLUSIVE.
fn sharing(ctx: &DeviceContext, concurrent: bool) -> (vk::SharingMode, Vec<u32>) {
    match ctx.transfer {
        Some(t) if concurrent && t.family != ctx.compute_queue_family => {
            (vk::SharingMode::CONCURRENT, vec![ctx.compute_queue_family, t.family])
        }
        _ => (vk::SharingMode::EXCLUSIVE, Vec::new()),
    }
}
