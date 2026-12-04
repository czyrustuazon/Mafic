//! Model graph + executor (M7): Qwen3 / Qwen3-MoE weights on the device and a session
//! that records one command buffer per forward call.

pub mod model;
pub mod reference;
pub mod session;

pub use model::{Arch, Model, ModelConfig};
pub use session::{argmax, gemm_min_tokens, Session, SessionConfig};
