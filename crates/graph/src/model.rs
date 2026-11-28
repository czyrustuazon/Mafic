//! Model description + device weights for the Qwen3 family (`qwen3` dense, `qwen3moe`).
//! Loading reads each GGUF tensor from disk and uploads it to its own device buffer.

use anyhow::{bail, ensure, Context, Result};
use std::time::Instant;

use vulkan_llm_gguf::{GgmlType, GgufFile, TensorInfo};
use vulkan_llm_kernels::quant::{QType, QK};
use vulkan_llm_runtime::{DeviceBuffer, DeviceContext, Submitter};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Qwen3,
    Qwen3Moe,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: Arch,
    pub n_layer: u32,
    pub dim: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub head_dim: u32,
    /// Dense FFN width (qwen3).
    pub ffn: u32,
    /// MoE (qwen3moe): experts, used per token, expert FFN width.
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub expert_ffn: u32,
    pub vocab: u32,
    pub eps: f32,
    pub rope_base: f64,
    pub context_length: u32,
}

impl ModelConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = match g.architecture() {
            Some("qwen3") => Arch::Qwen3,
            Some("qwen3moe") => Arch::Qwen3Moe,
            other => bail!("unsupported architecture {other:?} (supported: qwen3, qwen3moe)"),
        };
        let u = |k: &str| -> Result<u32> {
            Ok(g.arch_u64(k).with_context(|| format!("missing metadata {k}"))? as u32)
        };
        let n_head = u("attention.head_count")?;
        let dim = u("embedding_length")?;
        let head_dim = g.arch_u64("attention.key_length").map(|v| v as u32).unwrap_or(dim / n_head);
        let vocab = g
            .tensor("token_embd.weight")
            .context("missing token_embd.weight")?
            .dims[1] as u32;
        let moe = arch == Arch::Qwen3Moe;
        let cfg = Self {
            arch,
            n_layer: u("block_count")?,
            dim,
            n_head,
            n_kv_head: u("attention.head_count_kv")?,
            head_dim,
            ffn: u("feed_forward_length").unwrap_or(0),
            n_expert: if moe { u("expert_count")? } else { 0 },
            n_expert_used: if moe { u("expert_used_count")? } else { 0 },
            expert_ffn: if moe { u("expert_feed_forward_length")? } else { 0 },
            vocab,
            eps: g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            rope_base: g.arch_f64("rope.freq_base").unwrap_or(10_000.0),
            context_length: u("context_length").unwrap_or(4096),
        };
        ensure!(cfg.n_head % cfg.n_kv_head == 0, "heads not a multiple of kv heads");
        ensure!(cfg.dim as usize % QK == 0, "hidden size must be a multiple of {QK}");
        ensure!(cfg.head_dim <= 256 && cfg.head_dim % 2 == 0, "unsupported head_dim {}", cfg.head_dim);
        if moe {
            ensure!(cfg.n_expert <= 128 && cfg.n_expert_used <= 64, "unsupported expert counts");
            ensure!(
                g.arch_u64("expert_shared_feed_forward_length").unwrap_or(0) == 0,
                "shared experts are not supported yet"
            );
        }
        Ok(cfg)
    }

    pub fn q_dim(&self) -> u32 {
        self.n_head * self.head_dim
    }
    pub fn kv_dim(&self) -> u32 {
        self.n_kv_head * self.head_dim
    }
}

/// A weight on the device. For matrices, `n` rows of `k` (ggml dims `[k, n, experts]`).
pub struct Weight<'a> {
    pub q: QType,
    pub buf: DeviceBuffer<'a>,
    pub k: u32,
    pub n: u32,
    pub experts: u32,
}

pub enum Ffn<'a> {
    Dense { gate: Weight<'a>, up: Weight<'a>, down: Weight<'a> },
    Moe { router: Weight<'a>, gate: Weight<'a>, up: Weight<'a>, down: Weight<'a> },
}

pub struct Layer<'a> {
    pub attn_norm: Weight<'a>,
    pub q: Weight<'a>,
    pub k: Weight<'a>,
    pub v: Weight<'a>,
    pub o: Weight<'a>,
    pub q_norm: Weight<'a>,
    pub k_norm: Weight<'a>,
    pub ffn_norm: Weight<'a>,
    pub ffn: Ffn<'a>,
}

pub struct Model<'a> {
    pub cfg: ModelConfig,
    pub token_embd: Weight<'a>,
    pub layers: Vec<Layer<'a>>,
    pub output_norm: Weight<'a>,
    pub output: Weight<'a>,
    pub weight_bytes: u64,
}

fn qtype(t: &TensorInfo) -> Result<QType> {
    Ok(match t.ggml_type {
        GgmlType::F32 => QType::F32,
        GgmlType::Q4K => QType::Q4K,
        GgmlType::Q6K => QType::Q6K,
        other => bail!("tensor {}: type {other:?} not supported yet (F32, Q4_K, Q6_K)", t.name),
    })
}

struct Loader<'a, 'g> {
    ctx: &'a DeviceContext,
    sub: &'g Submitter<'a>,
    g: &'g GgufFile,
    bytes: u64,
    max_alloc: u64,
}

impl<'a> Loader<'a, '_> {
    fn load(&mut self, name: &str) -> Result<Weight<'a>> {
        let t = self.g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
        let q = qtype(t)?;
        let k = t.dims[0] as u32;
        let n = t.dims.get(1).copied().unwrap_or(1) as u32;
        let experts = t.dims.get(2).copied().unwrap_or(1) as u32;
        let len = t.bytes().context("tensor size")?;
        ensure!(
            len <= self.max_alloc,
            "{name}: {len} bytes exceeds maxMemoryAllocationSize {} (tensor splitting not implemented yet)",
            self.max_alloc
        );
        // F32 vectors (norms) may be shorter than a block; pad allocations to 16 bytes.
        let buf = DeviceBuffer::new(self.ctx, len.next_multiple_of(16))?;
        const CHUNK: u64 = 64 << 20;
        let mut tmp = vec![0u8; CHUNK.min(len) as usize];
        let mut off = 0;
        while off < len {
            let n_bytes = CHUNK.min(len - off) as usize;
            self.g.read_range(t, off, &mut tmp[..n_bytes])?;
            self.sub.upload_at(&buf, off, &tmp[..n_bytes])?;
            off += n_bytes as u64;
        }
        self.bytes += len;
        Ok(Weight { q, buf, k, n, experts })
    }
}

impl<'a> Model<'a> {
    pub fn load(ctx: &'a DeviceContext, g: &GgufFile) -> Result<Self> {
        let cfg = ModelConfig::from_gguf(g)?;
        let sub = Submitter::new(ctx)?;
        let mut l = Loader { ctx, sub: &sub, g, bytes: 0, max_alloc: ctx.max_memory_allocation_size() };
        let t0 = Instant::now();
        let token_embd = l.load("token_embd.weight")?;
        let output_norm = l.load("output_norm.weight")?;
        // Tied embeddings fall back to token_embd (not the case for the Qwen3 test models).
        let output = l.load("output.weight").or_else(|_| l.load("token_embd.weight"))?;
        let mut layers = Vec::with_capacity(cfg.n_layer as usize);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}.weight");
            let ffn = match cfg.arch {
                Arch::Qwen3 => Ffn::Dense {
                    gate: l.load(&p("ffn_gate"))?,
                    up: l.load(&p("ffn_up"))?,
                    down: l.load(&p("ffn_down"))?,
                },
                Arch::Qwen3Moe => Ffn::Moe {
                    router: l.load(&p("ffn_gate_inp"))?,
                    gate: l.load(&p("ffn_gate_exps"))?,
                    up: l.load(&p("ffn_up_exps"))?,
                    down: l.load(&p("ffn_down_exps"))?,
                },
            };
            layers.push(Layer {
                attn_norm: l.load(&p("attn_norm"))?,
                q: l.load(&p("attn_q"))?,
                k: l.load(&p("attn_k"))?,
                v: l.load(&p("attn_v"))?,
                o: l.load(&p("attn_output"))?,
                q_norm: l.load(&p("attn_q_norm"))?,
                k_norm: l.load(&p("attn_k_norm"))?,
                ffn_norm: l.load(&p("ffn_norm"))?,
                ffn,
            });
            log::debug!("loaded layer {i}");
        }
        let weight_bytes = l.bytes;
        log::info!(
            "loaded {} layers, {:.2} GiB in {:.1}s",
            cfg.n_layer,
            weight_bytes as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        );
        Ok(Self { cfg, token_embd, layers, output_norm, output, weight_bytes })
    }

    /// Every (type, n, k) the forward pass runs through `gemv_q`, for tuned pipelines.
    pub fn gemv_shapes(&self) -> Vec<(QType, u32, u32)> {
        let mut v = vec![(self.output.q, self.output.n, self.output.k)];
        for l in &self.layers {
            for w in [&l.q, &l.k, &l.v, &l.o] {
                v.push((w.q, w.n, w.k));
            }
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    for w in [gate, up, down] {
                        v.push((w.q, w.n, w.k));
                    }
                }
                Ffn::Moe { router, gate, up, down } => {
                    for w in [router, gate, up, down] {
                        v.push((w.q, w.n, w.k));
                    }
                }
            }
        }
        v.sort_by_key(|&(q, n, k)| (q as u8, n, k));
        v.dedup();
        v
    }
}
