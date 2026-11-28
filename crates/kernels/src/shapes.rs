//! Matmul shapes of the test model, Qwen3-30B-A3B (docs/PLAN.md § Test models).
//!
//! From the model config (hidden 2048, 32 Q / 4 KV heads × head_dim 128, 128 experts with
//! FFN 768, vocab 151 936). Confirm against GGUF metadata when the loader lands (M8).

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

/// Prefill batch (tokens) used for GEMM benchmarks; matches llama-bench pp512.
pub const PREFILL_M: u32 = 512;
