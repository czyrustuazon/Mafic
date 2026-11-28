use anyhow::{bail, Context, Result};
use ash::vk;
use ash::{Device, Entry, Instance};
use std::ffi::CStr;

use crate::debug::{self, DebugConfig, DebugMessenger};

pub struct DeviceContext {
    pub entry: Entry,
    pub instance: Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: Device,
    pub compute_queue: vk::Queue,
    pub compute_queue_family: u32,
    /// Valid timestamp bits on `compute_queue_family` (0 = no timestamps).
    pub timestamp_valid_bits: u32,
    /// Queue on a dedicated transfer family (TRANSFER without GRAPHICS/COMPUTE, i.e. the
    /// copy engine), when the device has one. M2b bandwidth probe now, M12 prefetch later.
    pub transfer: Option<TransferQueue>,
    pub properties: vk::PhysicalDeviceProperties,
    pub summary: PhysicalDeviceSummary,
    /// VK_KHR_cooperative_matrix enabled with an f16 × f16 → f32, 16×16×16, subgroup-scope
    /// configuration (tensor cores). Off with VULKAN_LLM_NO_COOPMAT=1.
    pub coopmat_f16: bool,
    /// Present when `VULKAN_LLM_VALIDATION=1` and the validation layer is installed.
    debug_messenger: Option<DebugMessenger>,
}

#[derive(Debug, Clone, Copy)]
pub struct TransferQueue {
    pub queue: vk::Queue,
    pub family: u32,
    pub timestamp_valid_bits: u32,
}

#[derive(Debug, Clone)]
pub struct PhysicalDeviceSummary {
    pub device_name: String,
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub subgroup_size: u32,
    pub max_compute_shared_memory_size: u32,
}

impl DeviceContext {
    pub fn bootstrap() -> Result<Self> {
        let entry = unsafe { Entry::load().context("load Vulkan entry")? };

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"vulkan-llm-smoke")
            .engine_name(c"vulkan-llm-runtime")
            .api_version(vk::API_VERSION_1_3);

        let debug_config = DebugConfig::detect(&entry);
        let layer_ptrs: Vec<_> = debug_config.layers.iter().map(|s| s.as_ptr()).collect();
        let ext_ptrs: Vec<_> = debug_config.extensions.iter().map(|s| s.as_ptr()).collect();
        let mut instance_messenger_info = debug::messenger_create_info();

        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layer_ptrs)
            .enabled_extension_names(&ext_ptrs);
        if debug_config.messenger {
            instance_info = instance_info.push_next(&mut instance_messenger_info);
        }

        let instance = unsafe {
            entry
                .create_instance(&instance_info, None)
                .context("create Vulkan instance")?
        };

        let debug_messenger = if debug_config.messenger {
            match DebugMessenger::new(&entry, &instance) {
                Ok(m) => Some(m),
                Err(e) => {
                    unsafe { instance.destroy_instance(None) };
                    return Err(e.context("create debug-utils messenger"));
                }
            }
        } else {
            None
        };

        let physical_devices = unsafe { instance.enumerate_physical_devices()? };
        if physical_devices.is_empty() {
            anyhow::bail!("no Vulkan physical devices");
        }

        let physical_device =
            select_physical_device(&instance, &physical_devices).with_context(|| {
                format!(
                    "select Vulkan device (set VULKAN_LLM_DEVICE_INDEX or VULKAN_LLM_PREFER_VENDOR=amd|nvidia; see docs/testing-amd.md)"
                )
            })?;

        let queue_family = physical_device
            .queue_families
            .iter()
            .position(|qf| qf.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .context("no compute queue family")? as u32;

        let properties =
            unsafe { instance.get_physical_device_properties(physical_device.handle) };
        require_vulkan_13(&instance, physical_device.handle, &properties)?;

        let transfer_family = physical_device
            .queue_families
            .iter()
            .position(|qf| {
                qf.queue_flags.contains(vk::QueueFlags::TRANSFER)
                    && !qf
                        .queue_flags
                        .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .map(|i| i as u32);

        let queue_priorities = [1.0f32];
        let mut queue_infos = vec![vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&queue_priorities)];
        if let Some(family) = transfer_family {
            queue_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&queue_priorities),
            );
        }

        // M3: subgroup-32 pipelines (requiredSubgroupSize), vkCmdWriteTimestamp2, and
        // maintenance4 because glslc's vulkan1.3 target emits LocalSizeId for
        // `local_size_x_id` (spec-constant workgroup sizes).
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .synchronization2(true)
            .maintenance4(true);
        // hostQueryReset: transfer-only queues can't record vkCmdResetQueryPool, so timed
        // copies on the copy engine reset their timestamp queries from the host.
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default().host_query_reset(true);
        let coopmat_f16 = probe_coopmat_f16(&entry, &instance, physical_device.handle);
        let mut coopmat_features = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut device_exts: Vec<*const std::ffi::c_char> = Vec::new();
        if coopmat_f16 {
            features12 = features12.shader_float16(true).vulkan_memory_model(true).vulkan_memory_model_device_scope(true);
            device_exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
        }

        let device = unsafe {
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_extension_names(&device_exts)
                .push_next(&mut features13)
                .push_next(&mut features12);
            let info = if coopmat_f16 { info.push_next(&mut coopmat_features) } else { info };
            instance
                .create_device(physical_device.handle, &info, None)
                .context("create logical device")?
        };

        let compute_queue = unsafe { device.get_device_queue(queue_family, 0) };
        let timestamp_valid_bits =
            physical_device.queue_families[queue_family as usize].timestamp_valid_bits;
        let transfer = transfer_family.map(|family| TransferQueue {
            queue: unsafe { device.get_device_queue(family, 0) },
            family,
            timestamp_valid_bits: physical_device.queue_families[family as usize]
                .timestamp_valid_bits,
        });

        let summary = query_summary(&instance, physical_device.handle, &properties)?;

        Ok(Self {
            entry,
            instance,
            physical_device: physical_device.handle,
            device,
            compute_queue,
            compute_queue_family: queue_family,
            timestamp_valid_bits,
            transfer,
            properties,
            summary,
            coopmat_f16,
            debug_messenger,
        })
    }

    /// Whether validation layers + messenger are active for this context.
    pub fn validation_enabled(&self) -> bool {
        self.debug_messenger.is_some()
    }

    /// `vendor:device:driver_version` (hex), same as the dossier's `fingerprint`. Autotune
    /// rows are only valid for the fingerprint they were measured on.
    pub fn fingerprint(&self) -> String {
        format!(
            "{:04x}:{:04x}:{:08x}",
            self.properties.vendor_id, self.properties.device_id, self.properties.driver_version
        )
    }

    /// `maxMemoryAllocationSize` (Vulkan 1.1): the biggest single allocation. 2 GiB on the
    /// 680M, so large tensors must be split.
    pub fn max_memory_allocation_size(&self) -> u64 {
        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11);
        unsafe {
            self.instance
                .get_physical_device_properties2(self.physical_device, &mut p2)
        };
        p11.max_memory_allocation_size
    }

    /// Filename stem shared by `profiles/device/` and `profiles/autotune/`.
    pub fn slug(&self) -> String {
        crate::dossier::slugify(&self.device_name().to_string_lossy(), self.properties.device_id)
    }

    pub fn device_name(&self) -> &CStr {
        unsafe { CStr::from_ptr(self.properties.device_name.as_ptr()) }
    }
}

impl Drop for DeviceContext {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            if let Some(m) = self.debug_messenger.as_mut() {
                m.destroy();
            }
            self.instance.destroy_instance(None);
        }
    }
}

struct PDScore {
    handle: vk::PhysicalDevice,
    queue_families: Vec<vk::QueueFamilyProperties>,
}

const VENDOR_AMD: u32 = 0x1002;
const VENDOR_NVIDIA: u32 = 0x10DE;

fn select_physical_device(
    instance: &Instance,
    devices: &[vk::PhysicalDevice],
) -> Result<PDScore> {
    let candidates = enumerate_compute_devices(instance, devices)?;
    if candidates.is_empty() {
        bail!("no Vulkan device with a compute queue");
    }

    if let Ok(index) = std::env::var("VULKAN_LLM_DEVICE_INDEX") {
        let index: usize = index.parse().context("VULKAN_LLM_DEVICE_INDEX must be a usize")?;
        return candidates
            .into_iter()
            .find(|c| c.index == index)
            .map(|c| c.pd)
            .with_context(|| format!("no compute-capable device at index {index}"));
    }

    if let Ok(vendor) = std::env::var("VULKAN_LLM_PREFER_VENDOR") {
        let vendor_id = match vendor.to_ascii_lowercase().as_str() {
            "amd" | "1002" => VENDOR_AMD,
            "nvidia" | "10de" => VENDOR_NVIDIA,
            other => bail!("unknown VULKAN_LLM_PREFER_VENDOR={other:?} (use amd or nvidia)"),
        };
        return pick_by_vendor(instance, candidates, vendor_id);
    }

    pick_by_default_score(instance, candidates)
}

struct Candidate {
    index: usize,
    pd: PDScore,
    vendor_id: u32,
}

fn enumerate_compute_devices(
    instance: &Instance,
    devices: &[vk::PhysicalDevice],
) -> Result<Vec<Candidate>> {
    let mut out = Vec::new();
    for (index, &pdev) in devices.iter().enumerate() {
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let has_compute = queue_families
            .iter()
            .any(|qf| qf.queue_flags.contains(vk::QueueFlags::COMPUTE));
        if !has_compute {
            continue;
        }
        out.push(Candidate {
            index,
            vendor_id: props.vendor_id,
            pd: PDScore {
                handle: pdev,
                queue_families,
            },
        });
    }
    Ok(out)
}

fn pick_by_vendor(
    instance: &Instance,
    mut candidates: Vec<Candidate>,
    vendor_id: u32,
) -> Result<PDScore> {
    candidates.retain(|c| c.vendor_id == vendor_id);
    if candidates.is_empty() {
        bail!("no compute device for vendor_id 0x{vendor_id:04X}");
    }
    pick_by_default_score(instance, candidates)
}

fn pick_by_default_score(instance: &Instance, candidates: Vec<Candidate>) -> Result<PDScore> {
    let mut best: Option<(i32, PDScore)> = None;

    for c in candidates {
        let props = unsafe { instance.get_physical_device_properties(c.pd.handle) };
        let mut score = 0i32;
        match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => score += 100,
            vk::PhysicalDeviceType::INTEGRATED_GPU => score += 10,
            _ => {}
        }
        if props.vendor_id == VENDOR_NVIDIA {
            score += 5;
        }

        if best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
            best = Some((score, c.pd));
        }
    }

    best.map(|(_, pd)| pd)
        .context("no suitable Vulkan compute device")
}

/// The runtime targets Vulkan 1.3: subgroup size control and synchronization2 are core there.
fn require_vulkan_13(
    instance: &Instance,
    pdev: vk::PhysicalDevice,
    properties: &vk::PhysicalDeviceProperties,
) -> Result<()> {
    let name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }.to_string_lossy();
    if properties.api_version < vk::API_VERSION_1_3 {
        bail!(
            "{name}: Vulkan 1.3 required, device reports {}.{}",
            vk::api_version_major(properties.api_version),
            vk::api_version_minor(properties.api_version)
        );
    }
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f13)
        .push_next(&mut f12);
    unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
    let missing: Vec<&str> = [
        ("subgroupSizeControl", f13.subgroup_size_control),
        ("computeFullSubgroups", f13.compute_full_subgroups),
        ("synchronization2", f13.synchronization2),
        ("maintenance4", f13.maintenance4),
        ("hostQueryReset", f12.host_query_reset),
    ]
    .into_iter()
    .filter(|(_, v)| *v != vk::TRUE)
    .map(|(n, _)| n)
    .collect();
    if !missing.is_empty() {
        bail!("{name}: missing Vulkan 1.3 features {missing:?}");
    }
    Ok(())
}

fn query_summary(
    instance: &Instance,
    pdev: vk::PhysicalDevice,
    properties: &vk::PhysicalDeviceProperties,
) -> Result<PhysicalDeviceSummary> {
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);

    unsafe {
        instance.get_physical_device_properties2(pdev, &mut props2);
    }

    let name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();

    Ok(PhysicalDeviceSummary {
        device_name: name,
        api_version: properties.api_version,
        driver_version: properties.driver_version,
        vendor_id: properties.vendor_id,
        device_id: properties.device_id,
        subgroup_size: subgroup.subgroup_size,
        max_compute_shared_memory_size: properties.limits.max_compute_shared_memory_size,
    })
}
/// Whether the device can run the tensor-core GEMM: VK_KHR_cooperative_matrix with a
/// subgroup-scope f16 × f16 → f32 16×16×16 configuration, plus shaderFloat16 and the Vulkan
/// memory model with device scope (glslang emits both for cooperative matrices).
fn probe_coopmat_f16(entry: &Entry, instance: &Instance, pdev: vk::PhysicalDevice) -> bool {
    if std::env::var("VULKAN_LLM_NO_COOPMAT").is_ok_and(|v| v == "1") {
        return false;
    }
    let has_ext = unsafe { instance.enumerate_device_extension_properties(pdev) }
        .map(|exts| {
            exts.iter().any(|e| {
                e.extension_name_as_c_str().is_ok_and(|n| n == ash::khr::cooperative_matrix::NAME)
            })
        })
        .unwrap_or(false);
    if !has_ext {
        return false;
    }
    let mut cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut cm).push_next(&mut f12);
    unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
    if cm.cooperative_matrix != vk::TRUE
        || f12.shader_float16 != vk::TRUE
        || f12.vulkan_memory_model != vk::TRUE
        || f12.vulkan_memory_model_device_scope != vk::TRUE
    {
        return false;
    }
    let loader = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    let props = unsafe { loader.get_physical_device_cooperative_matrix_properties(pdev) }.unwrap_or_default();
    props.iter().any(|p| {
        p.m_size == 16
            && p.n_size == 16
            && p.k_size == 16
            && p.a_type == vk::ComponentTypeKHR::FLOAT16
            && p.b_type == vk::ComponentTypeKHR::FLOAT16
            && p.c_type == vk::ComponentTypeKHR::FLOAT32
            && p.result_type == vk::ComponentTypeKHR::FLOAT32
            && p.scope == vk::ScopeKHR::SUBGROUP
    })
}
