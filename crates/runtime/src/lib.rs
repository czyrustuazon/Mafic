//! Vulkan device and compute harness (M1+).

mod bandwidth;
mod compute;
mod debug;
mod exec;
mod device;
mod dossier;
mod harness;
mod reduce;
pub mod spv;

pub use debug::{validation_issue_count, validation_requested, VALIDATION_ENV};
pub use exec::{AsRange, BufferRange, DescriptorArena, Pipeline, Recorder};
pub use device::{DeviceContext, PhysicalDeviceSummary, TransferQueue};
pub use dossier::{DeviceDossier, DOSSIER_SCHEMA_VERSION};
pub use bandwidth::{run_copy_bandwidth, BandwidthReport, CopyResult, Direction};
pub use compute::{ComputeKernel, DeviceBuffer, GpuBuffer, HostBuffer, KernelDesc, Submitter};
pub use harness::{run_vector_add_smoke, SmokeResult};
pub use reduce::{run_subgroup_reduce, ReduceResult, SUBGROUP_SIZE};
pub use spv::{shader, EmbeddedShader};
