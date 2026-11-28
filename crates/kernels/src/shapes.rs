//! Matmul shapes of the test models (docs/PLAN.md § Test models).
//!
//! From the model config (hidden 2048, 32 Q / 4 KV heads × head_dim 128, 128 experts with
//! FFN 768, vocab 151 936). Confirm against GGUF metadata when the loader lands (M8).

use crate::quant::QType;

/// One weight matrix: N output features × K inputs (row-major, like GGUF).
#[derive(Debug, Clone, Copy)]
pub struct WeightShape {
    pub name: &'static str,
    pub n: u32,
    pub k: u32,
}

pub const QWEN3_30B_A3B: &[WeightShape] = &[
    WeightShape { name: "attn_q", n: 4096, k: 2048 },
    WeightShape { name: "attn_k / attn_v", n: 512, k: 2048 },
    WeightShape { name: "attn_output", n: 2048, k: 4096 },
    WeightShape { name: "ffn_gate_inp (router)", n: 128, k: 2048 },
    WeightShape { name: "ffn_gate/up expert", n: 768, k: 2048 },
    WeightShape { name: "ffn_down expert", n: 2048, k: 768 },
    WeightShape { name: "output (lm_head)", n: 151_936, k: 2048 },
];

/// Quantized GEMV shapes (weight type as stored in the Q4_K_M GGUFs) for both test models
/// (M6a tuning). Some layers store ffn_down / attn_v as Q4_K instead of Q6_K, so those
/// shapes are listed under both types.
pub const QUANT_GEMV_SHAPES: &[(&str, QType, u32, u32)] = &[
    // Qwen3-30B-A3B (hidden 2048)
    ("30b attn_q", QType::Q4K, 4096, 2048),
    ("30b attn_k", QType::Q4K, 512, 2048),
    ("30b attn_v", QType::Q6K, 512, 2048),
    ("30b attn_v", QType::Q4K, 512, 2048),
    ("30b attn_output", QType::Q4K, 2048, 4096),
    ("30b router", QType::F32, 128, 2048),
    ("30b expert gate/up", QType::Q4K, 768, 2048),
    ("30b expert gate+up fused", QType::Q4K, 1536, 2048),
    ("30b expert down", QType::Q6K, 2048, 768),
    ("30b expert down", QType::Q4K, 2048, 768),
    ("30b lm_head", QType::Q6K, 151_936, 2048),
    // Qwen3-8B (hidden 4096)
    ("8b attn_q/output", QType::Q4K, 4096, 4096),
    ("8b attn_k", QType::Q4K, 1024, 4096),
    ("8b attn_v", QType::Q6K, 1024, 4096),
    ("8b attn_v", QType::Q4K, 1024, 4096),
    ("8b ffn_gate/up", QType::Q4K, 12_288, 4096),
    ("8b ffn_gate+up fused", QType::Q4K, 24_576, 4096),
    ("8b ffn_down", QType::Q6K, 4096, 12_288),
    ("8b ffn_down", QType::Q4K, 4096, 12_288),
    ("8b lm_head", QType::Q6K, 151_936, 4096),
];

/// Prefill batch (tokens) used for GEMM benchmarks; matches llama-bench pp512.
pub const PREFILL_M: u32 = 512;
