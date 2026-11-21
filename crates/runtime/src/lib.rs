//! Vulkan device and compute harness (M1+).

mod device;
mod harness;
mod spv;

pub use device::{DeviceContext, PhysicalDeviceSummary};
pub use harness::{run_vector_add_smoke, SmokeResult};