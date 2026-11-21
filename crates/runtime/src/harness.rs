use crate::device::DeviceContext;
use crate::spv::vector_add_spirv;
use anyhow::{Context, Result};
use ash::vk;
use ash::Device;
use std::time::Instant;

const ELEMENT_COUNT: u32 = 256;

#[derive(Debug)]
pub struct SmokeResult {
    pub device_name: String,
    pub subgroup_size: u32,
    pub samples_ok: bool,
    pub first_values: [f32; 4],
    pub dispatch_wall_ms: f64,
}

pub fn run_vector_add_smoke(ctx: &DeviceContext) -> Result<SmokeResult> {
    let device = &ctx.device;
    let started = Instant::now();

    let (buffer, memory, mapped) =
        create_storage_buffer(&ctx.instance, device, ctx.physical_device, ELEMENT_COUNT)?;

    {
        let slice = unsafe {
            std::slice::from_raw_parts_mut(mapped as *mut f32, ELEMENT_COUNT as usize)
        };
        slice.fill(1.0);
    }
    flush_if_needed(device, memory)?;

    let pipeline = build_vector_add_pipeline(device)?;

    let descriptor_pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&[vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                }]),
            None,
        )?
    };

    let descriptor_set_layout = pipeline.set_layout;
    let descriptor_set = {
        let layouts = [descriptor_set_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts);
        let sets = unsafe { device.allocate_descriptor_sets(&alloc_info)? };
        sets[0]
    };

    let buffer_info = vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);

    let write = vk::WriteDescriptorSet::default()
        .dst_set(descriptor_set)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(std::slice::from_ref(&buffer_info));

    unsafe {
        device.update_descriptor_sets(&[write], &[]);
    }

    let cmd_pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(ctx.compute_queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?
    };

    let cmd_buf = {
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let bufs = unsafe { device.allocate_command_buffers(&alloc_info)? };
        bufs[0]
    };

    unsafe {
        device.begin_command_buffer(
            cmd_buf,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;

        device.cmd_bind_pipeline(cmd_buf, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
        device.cmd_bind_descriptor_sets(
            cmd_buf,
            vk::PipelineBindPoint::COMPUTE,
            pipeline.layout,
            0,
            &[descriptor_set],
            &[],
        );
        device.cmd_dispatch(cmd_buf, ELEMENT_COUNT.div_ceil(64), 1, 1);
        device.end_command_buffer(cmd_buf)?;
    }

    let fence = unsafe {
        device.create_fence(&vk::FenceCreateInfo::default(), None)?
    };

    unsafe {
        device.queue_submit(
            ctx.compute_queue,
            &[vk::SubmitInfo::default().command_buffers(&[cmd_buf])],
            fence,
        )?;
        device.wait_for_fences(&[fence], true, u64::MAX)?;
    }

    let first_values = {
        let slice = unsafe {
            std::slice::from_raw_parts(mapped as *const f32, ELEMENT_COUNT as usize)
        };
        [slice[0], slice[1], slice[2], slice[3]]
    };

    let samples_ok = first_values
        .iter()
        .all(|&v| (v - 4.0).abs() < 1e-5);

    let dispatch_wall_ms = started.elapsed().as_secs_f64() * 1000.0;

    unsafe {
        device.unmap_memory(memory);
        device.free_memory(memory, None);
        device.destroy_buffer(buffer, None);
        device.destroy_fence(fence, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_descriptor_pool(descriptor_pool, None);
        device.destroy_pipeline(pipeline.pipeline, None);
        device.destroy_pipeline_layout(pipeline.layout, None);
        device.destroy_descriptor_set_layout(descriptor_set_layout, None);
        device.destroy_shader_module(pipeline.shader_module, None);
    }

    Ok(SmokeResult {
        device_name: ctx.summary.device_name.clone(),
        subgroup_size: ctx.summary.subgroup_size,
        samples_ok,
        first_values,
        dispatch_wall_ms,
    })
}

fn create_storage_buffer(
    instance: &ash::Instance,
    device: &Device,
    physical_device: vk::PhysicalDevice,
    count: u32,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut std::ffi::c_void)> {
    let size = (count as u64) * std::mem::size_of::<f32>() as u64;
    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?
    };

    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let memory_type = find_memory_type(
        instance,
        physical_device,
        requirements.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;

    let memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type),
            None,
        )?
    };

    unsafe {
        device.bind_buffer_memory(buffer, memory, 0)?;
    }

    let mapped = unsafe { device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty())? };

    Ok((buffer, memory, mapped))
}

fn find_memory_type(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
) -> Result<u32> {
    let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    for (i, ty) in memory_properties
        .memory_types
        .iter()
        .enumerate()
        .take(memory_properties.memory_types.len())
    {
        if (type_filter & (1 << i)) != 0 && ty.property_flags.contains(properties) {
            return Ok(i as u32);
        }
    }
    Err(anyhow::anyhow!("no matching memory type"))
}

fn flush_if_needed(device: &Device, memory: vk::DeviceMemory) -> Result<()> {
    unsafe {
        device.flush_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
            .memory(memory)
            .size(vk::WHOLE_SIZE)])?;
    }
    Ok(())
}

struct ComputePipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    shader_module: vk::ShaderModule,
}

fn build_vector_add_pipeline(device: &Device) -> Result<ComputePipeline> {
    let spv = vector_add_spirv();
    let shader_module = unsafe {
        device.create_shader_module(
            &vk::ShaderModuleCreateInfo::default().code(spv),
            None,
        )?
    };

    let set_layout_bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)];

    let set_layout = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_layout_bindings),
            None,
        )?
    };

    let layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]),
            None,
        )?
    };

    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader_module)
        .name(c"main");

    let pipeline = unsafe {
        let pipelines = device
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout)],
                None,
            )
            .map_err(|(_, err)| err)
            .context("create compute pipeline")?;
        pipelines[0]
    };

    Ok(ComputePipeline {
        pipeline,
        layout,
        set_layout,
        shader_module,
    })
}