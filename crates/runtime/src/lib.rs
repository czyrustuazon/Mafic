//! Vulkan device and compute harness (M1+).

mod bandwidth;
mod compute;
mod debug;
mod exec;
mod device;
mod dossier;
mod harness;
pub mod memory;
mod reduce;
mod spv_reflect;
pub mod spv;

pub use debug::{validation_issue_count, validation_requested, VALIDATION_ENV};
pub use exec::{AsRange, BufferRange, CopyQueue, DescriptorArena, Pipeline, Recorder, Timeline};
pub use device::{gpu_timeout_ns, DeviceContext, PhysicalDeviceSummary, TransferQueue, GPU_TIMEOUT_ENV, MAX_ALLOC_ENV, MAX_SHARED_ENV};
pub use memory::{fmt_bytes, parse_size, HeapStatus, MemClass, MemoryTracker, VRAM_BUDGET_ENV};
pub use dossier::{DeviceDossier, DOSSIER_SCHEMA_VERSION};
pub use bandwidth::{run_copy_bandwidth, BandwidthReport, CopyResult, Direction};
pub use compute::{shared_memory_bytes, ComputeKernel, DeviceBuffer, GpuBuffer, HostBuffer, KernelDesc, Submitter};
pub use harness::{run_vector_add_smoke, SmokeResult};
pub use reduce::{run_subgroup_reduce, ReduceResult, SUBGROUP_SIZE};
pub use spv::{shader, EmbeddedShader};
