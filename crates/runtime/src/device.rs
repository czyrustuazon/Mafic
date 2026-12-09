use anyhow::{bail, Context, Result};
use ash::vk;
use ash::{Device, Entry, Instance};
use std::ffi::CStr;

use crate::debug::{self, DebugConfig, DebugMessenger};
use crate::memory::{fmt_bytes, parse_size, HeapStatus, MemoryTracker, VRAM_BUDGET_ENV};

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
    /// configuration (tensor cores). Off with MAFIC_NO_COOPMAT=1.
    pub coopmat_f16: bool,
    /// storageBuffer16BitAccess + shaderFloat16 enabled: f16 KV cache (M13).
    pub storage_f16: bool,
    /// shaderIntegerDotProduct enabled and packed signed 4×8-bit dot products accelerated:
    /// the int8 batched-decode MoE GEMV (`gemv_dot_*`). Off with MAFIC_NO_DOT4=1.
    pub int_dot4x8: bool,
    /// VK_EXT_memory_budget enabled (heap budget/usage queries).
    pub memory_budget_ext: bool,
    /// VK_KHR_pipeline_executable_properties enabled (MAFIC_PIPELINE_STATS=1): every
    /// compute pipeline prints the driver's statistics (registers, spills, ...) on stderr.
    pub pipeline_stats: bool,
    /// M10 VRAM accounting and budget for every device-local allocation.
    pub memory: MemoryTracker,
    /// Present when `MAFIC_VALIDATION=1` and the validation layer is installed.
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
            .application_name(c"mafic-smoke")
            .engine_name(c"mafic-runtime")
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
                    "select Vulkan device (set MAFIC_DEVICE_INDEX or MAFIC_PREFER_VENDOR=amd|nvidia|intel; see docs/testing-amd.md)"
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
        // timelineSemaphore: M12 copy/compute overlap across the transfer and compute queues.
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default().host_query_reset(true).timeline_semaphore(true);
        let coopmat_f16 = probe_coopmat_f16(&entry, &instance, physical_device.handle);
        let mut coopmat_features = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut device_exts: Vec<*const std::ffi::c_char> = Vec::new();
        if coopmat_f16 {
            features12 = features12.shader_float16(true).vulkan_memory_model(true).vulkan_memory_model_device_scope(true);
            device_exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
        }
        // M13: f16 KV cache (16-bit storage buffers, f16 conversions in shaders).
        let storage_f16 = {
            let (mut f11, mut f12) = (vk::PhysicalDeviceVulkan11Features::default(), vk::PhysicalDeviceVulkan12Features::default());
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12);
            unsafe { instance.get_physical_device_features2(physical_device.handle, &mut f2) };
            f11.storage_buffer16_bit_access == vk::TRUE && f12.shader_float16 == vk::TRUE
        };
        let mut features11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(storage_f16);
        if storage_f16 {
            features12 = features12.shader_float16(true);
        }
        // Int8 dot products (dotPacked4x8EXT) for the batched-decode MoE GEMV: only where the
        // packed signed form is hardware-accelerated.
        let int_dot4x8 = std::env::var_os("MAFIC_NO_DOT4").is_none_or(|v| v != "1") && {
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
            unsafe { instance.get_physical_device_features2(physical_device.handle, &mut f2) };
            let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
            unsafe { instance.get_physical_device_properties2(physical_device.handle, &mut p2) };
            f13.shader_integer_dot_product == vk::TRUE && p13.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE
        };
        features13 = features13.shader_integer_dot_product(int_dot4x8);
        // M10: VK_EXT_memory_budget for per-heap budget/usage (WDDM demotion checks).
        let memory_budget_ext = has_device_extension(&instance, physical_device.handle, vk::EXT_MEMORY_BUDGET_NAME);
        if memory_budget_ext {
            device_exts.push(vk::EXT_MEMORY_BUDGET_NAME.as_ptr());
        }
        let pipeline_stats = std::env::var_os("MAFIC_PIPELINE_STATS").is_some_and(|v| v == "1")
            && has_device_extension(&instance, physical_device.handle, ash::khr::pipeline_executable_properties::NAME);
        let mut exec_features = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        if pipeline_stats {
            device_exts.push(ash::khr::pipeline_executable_properties::NAME.as_ptr());
        }

        let device = unsafe {
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_extension_names(&device_exts)
                .push_next(&mut features13)
                .push_next(&mut features12)
                .push_next(&mut features11);
            let info = if coopmat_f16 { info.push_next(&mut coopmat_features) } else { info };
            let info = if pipeline_stats { info.push_next(&mut exec_features) } else { info };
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

        let mut this = Self {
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
            storage_f16,
            int_dot4x8,
            memory_budget_ext,
            pipeline_stats,
            memory: MemoryTracker::new(u64::MAX),
            debug_messenger,
        };
        // Default budget: what the driver says this process can use now (no silent paging).
        let budget = match std::env::var(VRAM_BUDGET_ENV) {
            Ok(v) => parse_size(&v).with_context(|| format!("{VRAM_BUDGET_ENV}={v:?}"))?,
            Err(_) => this.available_vram(),
        };
        this.memory = MemoryTracker::new(budget);
        log::info!("VRAM budget {} (device-local heap {})", fmt_bytes(budget), fmt_bytes(this.device_local_heap().size));
        Ok(this)
    }

    /// Per-heap size, and budget/usage when VK_EXT_memory_budget is available.
    pub fn heap_status(&self) -> Vec<HeapStatus> {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mem = unsafe {
            if self.memory_budget_ext {
                let mut m2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
                self.instance.get_physical_device_memory_properties2(self.physical_device, &mut m2);
                m2.memory_properties
            } else {
                self.instance.get_physical_device_memory_properties(self.physical_device)
            }
        };
        (0..mem.memory_heap_count as usize)
            .map(|i| HeapStatus {
                index: i as u32,
                size: mem.memory_heaps[i].size,
                device_local: mem.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                budget: self.memory_budget_ext.then(|| budget.heap_budget[i]),
                usage: self.memory_budget_ext.then(|| budget.heap_usage[i]),
            })
            .collect()
    }

    /// The largest device-local heap (VRAM; on UMA the shared heap).
    pub fn device_local_heap(&self) -> HeapStatus {
        let heaps = self.heap_status();
        heaps
            .iter()
            .filter(|h| h.device_local)
            .max_by_key(|h| h.size)
            .or_else(|| heaps.iter().max_by_key(|h| h.size))
            .cloned()
            .expect("device has no memory heaps")
    }

    /// Device-local memory this process can still allocate without overcommitting:
    /// driver budget minus current usage, or 90% of the heap without VK_EXT_memory_budget.
    pub fn available_vram(&self) -> u64 {
        let h = self.device_local_heap();
        match (h.budget, h.usage) {
            (Some(b), Some(u)) => b.saturating_sub(u) + self.memory.used(),
            _ => h.size / 10 * 9,
        }
    }

    /// Error if the driver reports the device-local heap over its budget (the condition
    /// under which WDDM starts demoting allocations to system memory). Call after loading
    /// and around benchmarks.
    pub fn memory_check(&self) -> Result<()> {
        let h = self.device_local_heap();
        if let (Some(b), Some(u)) = (h.budget, h.usage) {
            if u > b {
                bail!(
                    "device-local heap over budget: driver usage {} > budget {} (ours: {}); \
                     the OS may be paging VRAM to system memory",
                    fmt_bytes(u),
                    fmt_bytes(b),
                    self.memory.breakdown()
                );
            }
        }
        Ok(())
    }

    /// One line: our usage by class vs budget, and the driver's view of the VRAM heap.
    pub fn memory_report(&self) -> String {
        let h = self.device_local_heap();
        let driver = match (h.usage, h.budget) {
            (Some(u), Some(b)) => format!("driver heap usage {} / budget {} / size {}", fmt_bytes(u), fmt_bytes(b), fmt_bytes(h.size)),
            _ => format!("heap size {} (no VK_EXT_memory_budget)", fmt_bytes(h.size)),
        };
        let pinned = match self.memory.pinned() {
            0 => String::new(),
            p => format!("; pinned host {}", fmt_bytes(p)),
        };
        format!(
            "VRAM: ours {} of budget {} (peak {}, {} allocations: {}); {driver}{pinned}",
            fmt_bytes(self.memory.used()),
            fmt_bytes(self.memory.budget()),
            fmt_bytes(self.memory.peak()),
            self.memory.allocations(),
            self.memory.breakdown()
        )
    }

    /// Whether `memory_type_index` lives on a device-local heap (counts toward the budget).
    pub(crate) fn memory_type_is_device_local(&self, memory_type_index: u32) -> bool {
        let mem = unsafe { self.instance.get_physical_device_memory_properties(self.physical_device) };
        let heap = mem.memory_types[memory_type_index as usize].heap_index as usize;
        mem.memory_heaps[heap].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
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

    /// The biggest single buffer: min(`maxMemoryAllocationSize`, `maxBufferSize`). 2 GiB on
    /// the 680M, so large tensors must be split. [`MAX_ALLOC_ENV`] lowers it to emulate a
    /// smaller device.
    pub fn max_memory_allocation_size(&self) -> u64 {
        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut p13);
        unsafe {
            self.instance
                .get_physical_device_properties2(self.physical_device, &mut p2)
        };
        let mut max = p11.max_memory_allocation_size;
        if p13.max_buffer_size > 0 {
            max = max.min(p13.max_buffer_size);
        }
        match env_size(MAX_ALLOC_ENV) {
            Some(v) => max.min(v),
            None => max,
        }
    }

    /// `maxComputeSharedMemorySize` (48 KiB on the 4090, 64 KiB on RDNA3, 32 KiB on the
    /// 680M). [`MAX_SHARED_ENV`] lowers it to emulate a smaller device.
    pub fn max_shared_memory(&self) -> u32 {
        let dev = self.properties.limits.max_compute_shared_memory_size;
        match env_size(MAX_SHARED_ENV) {
            Some(v) => dev.min(u32::try_from(v).unwrap_or(u32::MAX)),
            None => dev,
        }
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

/// Seconds a host wait on GPU work may take before it fails as a hang (default 120).
pub const GPU_TIMEOUT_ENV: &str = "MAFIC_GPU_TIMEOUT";
const GPU_TIMEOUT_DEFAULT_S: f64 = 120.0;

/// The wait deadline in ns, from [`GPU_TIMEOUT_ENV`] (read once).
pub fn gpu_timeout_ns() -> u64 {
    static NS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *NS.get_or_init(|| {
        let s = std::env::var(GPU_TIMEOUT_ENV)
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(GPU_TIMEOUT_DEFAULT_S);
        (s * 1e9) as u64
    })
}

/// Turn a failed wait into an error that says what likely happened.
fn wait_error(r: vk::Result, what: &str) -> anyhow::Error {
    let secs = gpu_timeout_ns() as f64 / 1e9;
    match r {
        vk::Result::TIMEOUT => anyhow::anyhow!(
            "GPU {what} did not finish within {secs} s: the GPU hung, or the OS reset it \
             (Windows TDR: one submission over ~2 s). If the work is legitimately this long, \
             raise {GPU_TIMEOUT_ENV} (seconds)"
        ),
        vk::Result::ERROR_DEVICE_LOST => anyhow::anyhow!(
            "GPU device lost during {what}: the GPU hung or was reset (Windows TDR), or the driver crashed"
        ),
        other => anyhow::anyhow!("waiting for GPU {what}: {other}"),
    }
}

impl DeviceContext {
    /// Wait for `fence`, failing after [`gpu_timeout_ns`] instead of blocking forever:
    /// after a GPU reset some drivers never signal and never report device loss.
    pub fn wait_fence(&self, fence: vk::Fence, what: &str) -> Result<()> {
        unsafe { self.device.wait_for_fences(&[fence], true, gpu_timeout_ns()) }.map_err(|r| wait_error(r, what))
    }

    /// Wait until timeline `sem` reaches `value`, with the same deadline as [`Self::wait_fence`].
    pub fn wait_semaphore(&self, sem: vk::Semaphore, value: u64, what: &str) -> Result<()> {
        let (sems, vals) = ([sem], [value]);
        let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
        unsafe { self.device.wait_semaphores(&info, gpu_timeout_ns()) }.map_err(|r| wait_error(r, what))
    }
}

/// Caps [`DeviceContext::max_memory_allocation_size`] (e.g. `2G` emulates the 680M).
pub const MAX_ALLOC_ENV: &str = "MAFIC_MAX_ALLOC";
/// Caps [`DeviceContext::max_shared_memory`] (e.g. `32K` emulates the 680M).
pub const MAX_SHARED_ENV: &str = "MAFIC_MAX_SHARED";

/// A size from an environment variable (`parse_size` syntax); unset or unparsable is None.
fn env_size(var: &str) -> Option<u64> {
    let v = std::env::var(var).ok()?;
    match parse_size(&v) {
        Ok(n) => Some(n),
        Err(e) => {
            log::warn!("ignoring {var}={v:?}: {e}");
            None
        }
    }
}

const VENDOR_AMD: u32 = 0x1002;
const VENDOR_NVIDIA: u32 = 0x10DE;
const VENDOR_INTEL: u32 = 0x8086;

/// `MAFIC_PREFER_VENDOR` value → PCI vendor id (name or hex id, case-insensitive).
fn parse_vendor(vendor: &str) -> Result<u32> {
    Ok(match vendor.trim().to_ascii_lowercase().trim_start_matches("0x") {
        "amd" | "1002" => VENDOR_AMD,
        "nvidia" | "10de" => VENDOR_NVIDIA,
        "intel" | "8086" => VENDOR_INTEL,
        _ => bail!("unknown MAFIC_PREFER_VENDOR={vendor:?} (use amd, nvidia or intel)"),
    })
}

fn select_physical_device(
    instance: &Instance,
    devices: &[vk::PhysicalDevice],
) -> Result<PDScore> {
    let candidates = enumerate_compute_devices(instance, devices)?;
    if candidates.is_empty() {
        bail!("no Vulkan device with a compute queue");
    }

    if let Ok(index) = std::env::var("MAFIC_DEVICE_INDEX") {
        let index: usize = index.parse().context("MAFIC_DEVICE_INDEX must be a usize")?;
        return candidates
            .into_iter()
            .find(|c| c.index == index)
            .map(|c| c.pd)
            .with_context(|| format!("no compute-capable device at index {index}"));
    }

    if let Ok(vendor) = std::env::var("MAFIC_PREFER_VENDOR") {
        return pick_by_vendor(instance, candidates, parse_vendor(&vendor)?);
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
        ("timelineSemaphore", f12.timeline_semaphore),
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
    if std::env::var("MAFIC_NO_COOPMAT").is_ok_and(|v| v == "1") {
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

fn has_device_extension(instance: &Instance, pdev: vk::PhysicalDevice, name: &CStr) -> bool {
    unsafe { instance.enumerate_device_extension_properties(pdev) }
        .map(|exts| exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name)))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_vendor_names_and_ids() {
        assert_eq!(parse_vendor("amd").unwrap(), VENDOR_AMD);
        assert_eq!(parse_vendor("NVIDIA").unwrap(), VENDOR_NVIDIA);
        assert_eq!(parse_vendor("intel").unwrap(), VENDOR_INTEL);
        assert_eq!(parse_vendor("0x8086").unwrap(), VENDOR_INTEL);
        assert_eq!(parse_vendor("10DE").unwrap(), VENDOR_NVIDIA);
        assert!(parse_vendor("qualcomm").is_err());
    }
}
