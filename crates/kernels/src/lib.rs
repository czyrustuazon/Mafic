//! Kernel host code: dispatch builders, CPU references and test shapes.
//!
//! The GLSL lives in `crates/runtime/shaders` (one build script compiles and embeds all
//! SPIR-V); this crate picks variants, fills specialization constants and checks results.

pub mod matmul;
pub mod reference;
pub mod shapes;

pub use matmul::{
    run_gemm, run_gemv, Check, GemmConfig, GemmProblem, GemvConfig, GemvProblem, MatmulRun,
    Timing, WeightType,
};
