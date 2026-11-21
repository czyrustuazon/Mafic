//! Vulkan device and compute harness (M1+).

mod debug;
mod device;
mod harness;
mod spv;

pub use debug::{validation_issue_count, validation_requested, VALIDATION_ENV};
pub use device::{DeviceContext, PhysicalDeviceSummary};
pub use harness::{run_vector_add_smoke, SmokeResult};
