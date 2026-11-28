//! M2 device dossier: everything later milestones need to know about a physical device,
//! serialized to `profiles/device/<slug>.json`.
//!
//! Only instance-level queries are used, so collecting a dossier needs no extra device
//! features or extensions enabled.

use anyhow::Result;
use ash::vk;
use ash::{Entry, Instance};
use serde::Serialize;
use std::ffi::{c_char, CStr};

pub const DOSSIER_SCHEMA_VERSION: u32 = 1;

/// Shapes the residency / tiling code cares about once ReBAR-style heaps exceed this.
const REBAR_MIN_HEAP_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Serialize)]
pub struct DeviceDossier {
    pub schema_version: u32,
    pub device: DeviceIdentity,
    pub limits: ComputeLimits,
    pub subgroup: SubgroupInfo,
    pub features: FeatureSupport,
    pub integer_dot_product: Option<IntegerDotProductInfo>,
    pub cooperative_matrix: Vec<CooperativeMatrixShape>,
    pub queue_families: Vec<QueueFamilyInfo>,
    pub memory: MemoryInfo,
    pub checks: Vec<Check>,
    pub extensions: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeviceIdentity {
    pub name: String,
    /// Filename stem for `profiles/device/<slug>.json` (name + device id; integrated GPUs
    /// often share a marketing name).
    pub slug: String,
    /// `vendor:device:driver_version` (hex); autotune DB rows key on this.
    pub fingerprint: String,
    pub device_type: String,
    pub vendor_id: String,
    pub device_id: String,
    pub api_version: String,
    pub driver_version_raw: u32,
    pub driver_version: String,
    pub driver_id: Option<String>,
    pub driver_name: Option<String>,
    pub driver_info: Option<String>,
    pub conformance_version: Option<String>,
    pub device_uuid: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ComputeLimits {
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_size: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_storage_buffer_range: u32,
    pub max_memory_allocation_size: Option<u64>,
    pub max_buffer_size: Option<u64>,
    pub max_push_constants_size: u32,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub min_storage_buffer_offset_alignment: u64,
    pub non_coherent_atom_size: u64,
    pub timestamp_period_ns: f32,
    pub timestamp_compute_and_graphics: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SubgroupInfo {
    /// Driver default. AMD reports 64 here even though it can run wave32.
    pub default_size: u32,
    pub min_size: Option<u32>,
    pub max_size: Option<u32>,
    pub required_size_stages: Vec<String>,
    pub max_compute_workgroup_subgroups: Option<u32>,
    pub supported_stages: Vec<String>,
    pub supported_operations: Vec<String>,
    pub quad_operations_in_all_stages: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct FeatureSupport {
    pub shader_float16: bool,
    pub shader_int8: bool,
    pub shader_int16: bool,
    pub shader_int64: bool,
    pub shader_float64: bool,
    pub storage_buffer_16bit_access: bool,
    pub uniform_and_storage_buffer_16bit_access: bool,
    pub storage_buffer_8bit_access: bool,
    pub uniform_and_storage_buffer_8bit_access: bool,
    pub subgroup_size_control: bool,
    pub compute_full_subgroups: bool,
    pub synchronization2: bool,
    pub timeline_semaphore: bool,
    pub buffer_device_address: bool,
    pub vulkan_memory_model: bool,
    pub maintenance4: bool,
    pub shader_integer_dot_product: bool,
    pub cooperative_matrix: bool,
    pub memory_budget: bool,
}

/// Which integer dot-product forms are hardware-accelerated (Vulkan 1.3 core).
#[derive(Debug, Clone, Serialize)]
pub struct IntegerDotProductInfo {
    pub int8_unsigned: bool,
    pub int8_signed: bool,
    pub int8_mixed: bool,
    pub packed_4x8_unsigned: bool,
    pub packed_4x8_signed: bool,
    pub packed_4x8_mixed: bool,
    pub packed_4x8_signed_accumulating_saturating: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CooperativeMatrixShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_type: String,
    pub b_type: String,
    pub c_type: String,
    pub result_type: String,
    pub saturating_accumulation: bool,
    pub scope: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct QueueFamilyInfo {
    pub index: u32,
    pub flags: Vec<String>,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    /// TRANSFER without GRAPHICS/COMPUTE: the copy engine M12 wants for prefetch.
    pub dedicated_transfer: bool,
    /// COMPUTE without GRAPHICS (async compute).
    pub dedicated_compute: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryInfo {
    pub heaps: Vec<MemoryHeapInfo>,
    pub types: Vec<MemoryTypeInfo>,
    pub device_local_bytes: u64,
    /// A DEVICE_LOCAL | HOST_VISIBLE type on a heap > 256 MiB (resizable BAR / UMA).
    pub rebar: bool,
    /// Integrated GPU: "VRAM" is carved from system RAM; PCIe residency results don't apply.
    pub unified_memory: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryHeapInfo {
    pub index: u32,
    pub size_bytes: u64,
    pub size_gib: f64,
    pub flags: Vec<String>,
    /// `VK_EXT_memory_budget` snapshot at dossier time (varies run to run).
    pub budget_bytes: Option<u64>,
    pub usage_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryTypeInfo {
    pub index: u32,
    pub heap_index: u32,
    pub flags: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub name: String,
    pub ok: bool,
    pub detail: String,
}

impl DeviceDossier {
    pub fn collect(entry: &Entry, instance: &Instance, pdev: vk::PhysicalDevice) -> Result<Self> {
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let api = props.api_version;
        let has_12 = api >= vk::API_VERSION_1_2;
        let has_13 = api >= vk::API_VERSION_1_3;

        let extensions = device_extensions(instance, pdev)?;
        let has_ext = |name: &CStr| extensions.iter().any(|e| e.as_str() == name.to_str().unwrap());
        let has_coopmat_ext = has_ext(vk::KHR_COOPERATIVE_MATRIX_NAME);
        let has_budget_ext = has_ext(vk::EXT_MEMORY_BUDGET_NAME);

        // --- properties ---------------------------------------------------------------
        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut subgroup_legacy = vk::PhysicalDeviceSubgroupProperties::default();
        unsafe {
            if has_12 {
                let mut p2 = vk::PhysicalDeviceProperties2::default()
                    .push_next(&mut p11)
                    .push_next(&mut p12);
                instance.get_physical_device_properties2(pdev, &mut p2);
            } else {
                let mut p2 =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_legacy);
                instance.get_physical_device_properties2(pdev, &mut p2);
            }
            if has_13 {
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
                instance.get_physical_device_properties2(pdev, &mut p2);
            }
        }

        // --- features -----------------------------------------------------------------
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let core_features = unsafe {
            let mut f2 = vk::PhysicalDeviceFeatures2::default();
            instance.get_physical_device_features2(pdev, &mut f2);
            if has_12 {
                let mut f2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut f11)
                    .push_next(&mut f12);
                instance.get_physical_device_features2(pdev, &mut f2);
            }
            if has_13 {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
                instance.get_physical_device_features2(pdev, &mut f2);
            }
            if has_coopmat_ext {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fcm);
                instance.get_physical_device_features2(pdev, &mut f2);
            }
            f2.features
        };

        // --- memory -------------------------------------------------------------------
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mem = unsafe {
            if has_budget_ext {
                let mut m2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
                instance.get_physical_device_memory_properties2(pdev, &mut m2);
                m2.memory_properties
            } else {
                instance.get_physical_device_memory_properties(pdev)
            }
        };

        let coopmat = if has_coopmat_ext && fcm.cooperative_matrix == vk::TRUE {
            let ext = ash::khr::cooperative_matrix::Instance::new(entry, instance);
            match unsafe { ext.get_physical_device_cooperative_matrix_properties(pdev) } {
                Ok(list) => list
                    .iter()
                    .map(|c| CooperativeMatrixShape {
                        m: c.m_size,
                        n: c.n_size,
                        k: c.k_size,
                        a_type: component_type_name(c.a_type),
                        b_type: component_type_name(c.b_type),
                        c_type: component_type_name(c.c_type),
                        result_type: component_type_name(c.result_type),
                        saturating_accumulation: c.saturating_accumulation == vk::TRUE,
                        scope: format!("{:?}", c.scope),
                    })
                    .collect(),
                Err(e) => {
                    log::warn!("cooperative matrix properties query failed: {e}");
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        let queue_families: Vec<QueueFamilyInfo> =
            unsafe { instance.get_physical_device_queue_family_properties(pdev) }
                .iter()
                .enumerate()
                .map(|(i, qf)| {
                    let f = qf.queue_flags;
                    let graphics = f.contains(vk::QueueFlags::GRAPHICS);
                    let compute = f.contains(vk::QueueFlags::COMPUTE);
                    QueueFamilyInfo {
                        index: i as u32,
                        flags: flag_names(f),
                        queue_count: qf.queue_count,
                        timestamp_valid_bits: qf.timestamp_valid_bits,
                        dedicated_transfer: f.contains(vk::QueueFlags::TRANSFER)
                            && !graphics
                            && !compute,
                        dedicated_compute: compute && !graphics,
                    }
                })
                .collect();

        let heaps: Vec<MemoryHeapInfo> = (0..mem.memory_heap_count as usize)
            .map(|i| {
                let h = mem.memory_heaps[i];
                MemoryHeapInfo {
                    index: i as u32,
                    size_bytes: h.size,
                    size_gib: round2(h.size as f64 / (1u64 << 30) as f64),
                    flags: flag_names(h.flags),
                    budget_bytes: has_budget_ext.then(|| budget.heap_budget[i]),
                    usage_bytes: has_budget_ext.then(|| budget.heap_usage[i]),
                }
            })
            .collect();
        let types: Vec<MemoryTypeInfo> = (0..mem.memory_type_count as usize)
            .map(|i| {
                let t = mem.memory_types[i];
                MemoryTypeInfo {
                    index: i as u32,
                    heap_index: t.heap_index,
                    flags: flag_names(t.property_flags),
                }
            })
            .collect();
        let device_local_bytes = heaps
            .iter()
            .zip(0..)
            .filter(|(_, i)| {
                mem.memory_heaps[*i as usize]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|(h, _)| h.size_bytes)
            .sum();
        let rebar = (0..mem.memory_type_count as usize).any(|i| {
            let t = mem.memory_types[i];
            t.property_flags.contains(
                vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE,
            ) && mem.memory_heaps[t.heap_index as usize].size > REBAR_MIN_HEAP_BYTES
        });
        let unified_memory = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;

        // --- identity -----------------------------------------------------------------
        let name = c_str(&props.device_name);
        let driver_version = decode_driver_version(props.vendor_id, props.driver_version);
        let device = DeviceIdentity {
            slug: slugify(&name, props.device_id),
            fingerprint: format!(
                "{:04x}:{:04x}:{:08x}",
                props.vendor_id, props.device_id, props.driver_version
            ),
            name,
            device_type: format!("{:?}", props.device_type),
            vendor_id: format!("0x{:04X}", props.vendor_id),
            device_id: format!("0x{:04X}", props.device_id),
            api_version: format_api_version(api),
            driver_version_raw: props.driver_version,
            driver_version,
            driver_id: has_12.then(|| format!("{:?}", p12.driver_id)),
            driver_name: has_12.then(|| c_str(&p12.driver_name)),
            driver_info: has_12.then(|| c_str(&p12.driver_info)),
            conformance_version: has_12.then(|| {
                let c = p12.conformance_version;
                format!("{}.{}.{}.{}", c.major, c.minor, c.subminor, c.patch)
            }),
            device_uuid: has_12.then(|| hex(&p11.device_uuid)),
        };

        let l = &props.limits;
        let limits = ComputeLimits {
            max_compute_shared_memory_size: l.max_compute_shared_memory_size,
            max_compute_work_group_count: l.max_compute_work_group_count,
            max_compute_work_group_size: l.max_compute_work_group_size,
            max_compute_work_group_invocations: l.max_compute_work_group_invocations,
            max_storage_buffer_range: l.max_storage_buffer_range,
            max_memory_allocation_size: has_12.then_some(p11.max_memory_allocation_size),
            // maxBufferSize is Maintenance4Properties (core in 1.3).
            max_buffer_size: has_13.then(|| max_buffer_size(instance, pdev)),
            max_push_constants_size: l.max_push_constants_size,
            max_bound_descriptor_sets: l.max_bound_descriptor_sets,
            max_per_stage_descriptor_storage_buffers: l.max_per_stage_descriptor_storage_buffers,
            min_storage_buffer_offset_alignment: l.min_storage_buffer_offset_alignment,
            non_coherent_atom_size: l.non_coherent_atom_size,
            timestamp_period_ns: l.timestamp_period,
            timestamp_compute_and_graphics: l.timestamp_compute_and_graphics == vk::TRUE,
        };

        let subgroup = if has_12 {
            SubgroupInfo {
                default_size: p11.subgroup_size,
                min_size: has_13.then_some(p13.min_subgroup_size),
                max_size: has_13.then_some(p13.max_subgroup_size),
                required_size_stages: if has_13 {
                    flag_names(p13.required_subgroup_size_stages)
                } else {
                    Vec::new()
                },
                max_compute_workgroup_subgroups: has_13
                    .then_some(p13.max_compute_workgroup_subgroups),
                supported_stages: flag_names(p11.subgroup_supported_stages),
                supported_operations: flag_names(p11.subgroup_supported_operations),
                quad_operations_in_all_stages: p11.subgroup_quad_operations_in_all_stages
                    == vk::TRUE,
            }
        } else {
            SubgroupInfo {
                default_size: subgroup_legacy.subgroup_size,
                min_size: None,
                max_size: None,
                required_size_stages: Vec::new(),
                max_compute_workgroup_subgroups: None,
                supported_stages: flag_names(subgroup_legacy.supported_stages),
                supported_operations: flag_names(subgroup_legacy.supported_operations),
                quad_operations_in_all_stages: subgroup_legacy.quad_operations_in_all_stages
                    == vk::TRUE,
            }
        };

        let b = |v: vk::Bool32| v == vk::TRUE;
        let features = FeatureSupport {
            shader_float16: b(f12.shader_float16),
            shader_int8: b(f12.shader_int8),
            shader_int16: b(core_features.shader_int16),
            shader_int64: b(core_features.shader_int64),
            shader_float64: b(core_features.shader_float64),
            storage_buffer_16bit_access: b(f11.storage_buffer16_bit_access),
            uniform_and_storage_buffer_16bit_access: b(
                f11.uniform_and_storage_buffer16_bit_access,
            ),
            storage_buffer_8bit_access: b(f12.storage_buffer8_bit_access),
            uniform_and_storage_buffer_8bit_access: b(f12.uniform_and_storage_buffer8_bit_access),
            subgroup_size_control: b(f13.subgroup_size_control),
            compute_full_subgroups: b(f13.compute_full_subgroups),
            synchronization2: b(f13.synchronization2),
            timeline_semaphore: b(f12.timeline_semaphore),
            buffer_device_address: b(f12.buffer_device_address),
            vulkan_memory_model: b(f12.vulkan_memory_model),
            maintenance4: b(f13.maintenance4),
            shader_integer_dot_product: b(f13.shader_integer_dot_product),
            cooperative_matrix: b(fcm.cooperative_matrix),
            memory_budget: has_budget_ext,
        };

        let integer_dot_product = has_13.then(|| IntegerDotProductInfo {
            int8_unsigned: b(p13.integer_dot_product8_bit_unsigned_accelerated),
            int8_signed: b(p13.integer_dot_product8_bit_signed_accelerated),
            int8_mixed: b(p13.integer_dot_product8_bit_mixed_signedness_accelerated),
            packed_4x8_unsigned: b(p13.integer_dot_product4x8_bit_packed_unsigned_accelerated),
            packed_4x8_signed: b(p13.integer_dot_product4x8_bit_packed_signed_accelerated),
            packed_4x8_mixed: b(
                p13.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated,
            ),
            packed_4x8_signed_accumulating_saturating: b(
                p13.integer_dot_product_accumulating_saturating4x8_bit_packed_signed_accelerated,
            ),
        });

        let mut dossier = Self {
            schema_version: DOSSIER_SCHEMA_VERSION,
            device,
            limits,
            subgroup,
            features,
            integer_dot_product,
            cooperative_matrix: coopmat,
            queue_families,
            memory: MemoryInfo {
                heaps,
                types,
                device_local_bytes,
                rebar,
                unified_memory,
            },
            checks: Vec::new(),
            extensions,
        };
        dossier.checks = dossier.run_checks(api);
        Ok(dossier)
    }

    /// Plan gates that depend only on device capabilities (see docs/workstreams/subgroup-wave32.md).
    fn run_checks(&self, api: u32) -> Vec<Check> {
        let s = &self.subgroup;
        let f = &self.features;
        let mut out = Vec::new();
        let mut check = |name: &str, ok: bool, detail: String| {
            out.push(Check {
                name: name.to_owned(),
                ok,
                detail,
            })
        };

        check(
            "vulkan_1_3",
            api >= vk::API_VERSION_1_3,
            format!("device apiVersion {}", self.device.api_version),
        );
        let in_range = matches!((s.min_size, s.max_size), (Some(lo), Some(hi)) if lo <= 32 && 32 <= hi);
        check(
            "subgroup_32_in_range",
            in_range,
            format!(
                "min={:?} max={:?} default={}",
                s.min_size, s.max_size, s.default_size
            ),
        );
        let compute_stage = s.required_size_stages.iter().any(|x| x == "COMPUTE");
        check(
            "required_subgroup_size_compute",
            compute_stage,
            format!("requiredSubgroupSizeStages={:?}", s.required_size_stages),
        );
        check(
            "subgroup_size_control",
            f.subgroup_size_control && f.compute_full_subgroups,
            format!(
                "subgroupSizeControl={} computeFullSubgroups={}",
                f.subgroup_size_control, f.compute_full_subgroups
            ),
        );
        let ops_needed = ["BASIC", "ARITHMETIC", "BALLOT", "SHUFFLE", "SHUFFLE_RELATIVE"];
        let missing: Vec<&str> = ops_needed
            .iter()
            .copied()
            .filter(|op| !s.supported_operations.iter().any(|x| x == op))
            .collect();
        let compute_ops = s.supported_stages.iter().any(|x| x == "COMPUTE");
        check(
            "subgroup_ops_compute",
            missing.is_empty() && compute_ops,
            if missing.is_empty() {
                "basic/arithmetic/ballot/shuffle in COMPUTE".to_owned()
            } else {
                format!("missing {missing:?}")
            },
        );
        check(
            "fp16_storage_and_math",
            f.shader_float16 && f.storage_buffer_16bit_access,
            format!(
                "shaderFloat16={} storageBuffer16BitAccess={}",
                f.shader_float16, f.storage_buffer_16bit_access
            ),
        );
        check(
            "int8_storage_and_math",
            f.shader_int8 && f.storage_buffer_8bit_access,
            format!(
                "shaderInt8={} storageBuffer8BitAccess={}",
                f.shader_int8, f.storage_buffer_8bit_access
            ),
        );
        check(
            "timestamps_on_compute_queue",
            self.limits.timestamp_period_ns > 0.0
                && self
                    .queue_families
                    .iter()
                    .any(|q| q.flags.iter().any(|x| x == "COMPUTE") && q.timestamp_valid_bits > 0),
            format!("timestampPeriod={} ns", self.limits.timestamp_period_ns),
        );
        check(
            "timeline_semaphore",
            f.timeline_semaphore,
            "needed for M12 copy/compute overlap".to_owned(),
        );
        check(
            "dedicated_transfer_queue",
            self.queue_families.iter().any(|q| q.dedicated_transfer),
            "M12 prefetch on copy engine".to_owned(),
        );
        check(
            "memory_budget",
            f.memory_budget,
            "VK_EXT_memory_budget for M10".to_owned(),
        );
        check(
            "discrete_vram",
            !self.memory.unified_memory,
            if self.memory.unified_memory {
                "integrated GPU: PCIe residency (M2b, M10-M13) not measurable here".to_owned()
            } else {
                format!(
                    "{:.1} GiB device-local",
                    self.memory.device_local_bytes as f64 / (1u64 << 30) as f64
                )
            },
        );
        out
    }
}

/// ash 0.38 predates bf16/fp8 component types; keep unknown values explicit, not guessed.
fn component_type_name(t: vk::ComponentTypeKHR) -> String {
    let s = format!("{t:?}");
    if s.chars().all(|c| c.is_ascii_digit()) {
        format!("UNKNOWN_{s}")
    } else {
        s
    }
}

fn max_buffer_size(instance: &Instance, pdev: vk::PhysicalDevice) -> u64 {
    let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut m4);
    unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
    m4.max_buffer_size
}

fn device_extensions(instance: &Instance, pdev: vk::PhysicalDevice) -> Result<Vec<String>> {
    let exts = unsafe { instance.enumerate_device_extension_properties(pdev)? };
    let mut names: Vec<String> = exts.iter().map(|e| c_str(&e.extension_name)).collect();
    names.sort();
    Ok(names)
}

/// ash prints flags as `A | B`; split into names (empty flags → empty list).
fn flag_names<T: std::fmt::Debug>(flags: T) -> Vec<String> {
    let s = format!("{flags:?}");
    if s.is_empty() || s == "empty" || s == "(empty)" || s == "0" {
        return Vec::new();
    }
    s.split(" | ").map(str::to_owned).collect()
}

fn c_str(chars: &[c_char]) -> String {
    let bytes: Vec<u8> = chars
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn format_api_version(v: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(v),
        vk::api_version_minor(v),
        vk::api_version_patch(v)
    )
}

/// Vendor-specific `driverVersion` packing (same scheme as vulkan.gpuinfo.org).
fn decode_driver_version(vendor_id: u32, v: u32) -> String {
    match vendor_id {
        0x10DE => format!(
            "{}.{}.{}.{}",
            (v >> 22) & 0x3ff,
            (v >> 14) & 0xff,
            (v >> 6) & 0xff,
            v & 0x3f
        ),
        // Intel on Windows
        0x8086 if cfg!(windows) => format!("{}.{}", v >> 14, v & 0x3fff),
        _ => format_api_version(v),
    }
}

pub(crate) fn slugify(name: &str, device_id: u32) -> String {
    let mut slug = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
        } else if !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let slug = slug.trim_matches('-');
    format!("{slug}-{device_id:04x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_includes_device_id() {
        assert_eq!(
            slugify("AMD Radeon(TM) Graphics", 0x1681),
            "amd-radeon-tm-graphics-1681"
        );
        assert_eq!(
            slugify("NVIDIA GeForce RTX 4090", 0x2684),
            "nvidia-geforce-rtx-4090-2684"
        );
    }

    #[test]
    fn nvidia_driver_version_decodes() {
        // 566.36.0.0 packed per NVIDIA scheme
        let v = (566 << 22) | (36 << 14);
        assert_eq!(decode_driver_version(0x10DE, v), "566.36.0.0");
    }

    #[test]
    fn flags_split() {
        assert_eq!(
            flag_names(vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER),
            vec!["COMPUTE", "TRANSFER"]
        );
        assert!(flag_names(vk::MemoryPropertyFlags::empty()).is_empty());
    }
}
