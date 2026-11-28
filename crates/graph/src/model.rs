//! Model description + device weights for the Qwen3 family (`qwen3` dense, `qwen3moe`).
//! Loading reads each GGUF tensor from disk and uploads it to its own device buffer.

use anyhow::{bail, ensure, Context, Result};
use std::time::Instant;

use vulkan_llm_gguf::{GgmlType, GgufFile, TensorInfo};
use vulkan_llm_kernels::quant::{QType, QK};
use vulkan_llm_runtime::{fmt_bytes, AsRange, BufferRange, DeviceBuffer, DeviceContext, HostBuffer, MemClass, Submitter};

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

/// Where a weight's bytes live: VRAM, or (M11) pinned system memory that the GPU either
/// reads directly over PCIe (batch-1 decode touches only the routed experts) or copies into
/// a VRAM slot before use (prefill / batches touch most experts).
pub enum WeightBuf<'a> {
    Device(DeviceBuffer<'a>),
    Host(HostBuffer<'a>),
}

/// A weight. For matrices, `n` rows of `k` (ggml dims `[k, n, experts]`).
pub struct Weight<'a> {
    pub q: QType,
    pub buf: WeightBuf<'a>,
    pub k: u32,
    pub n: u32,
    pub experts: u32,
    /// Bytes of tensor data (the allocation may be padded).
    pub bytes: u64,
}

impl Weight<'_> {
    /// The whole buffer, wherever it lives (shaders can bind host-visible memory too).
    pub fn range(&self) -> BufferRange {
        match &self.buf {
            WeightBuf::Device(b) => b.whole(),
            WeightBuf::Host(b) => b.whole(),
        }
    }

    pub fn is_host(&self) -> bool {
        matches!(self.buf, WeightBuf::Host(_))
    }
}

pub enum Ffn<'a> {
    Dense { gate_up: GateUp<'a>, down: Weight<'a> },
    Moe { router: Weight<'a>, gate_up: GateUp<'a>, down: Weight<'a> },
}

/// FFN gate and up projections. When both have the same type they are concatenated at load
/// time, per expert, into one `[experts][2n][k]` matrix (gate rows, then up rows), so one
/// GEMV computes both and the result feeds `swiglu_fused`.
pub enum GateUp<'a> {
    /// `n` = 2 × FFN width.
    Fused(Weight<'a>),
    Separate { gate: Weight<'a>, up: Weight<'a> },
}

impl<'a> GateUp<'a> {
    fn weights(&self) -> Vec<&Weight<'a>> {
        match self {
            GateUp::Fused(w) => vec![w],
            GateUp::Separate { gate, up } => vec![gate, up],
        }
    }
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
    /// M11: which expert layers live in pinned host memory.
    pub plan: ResidencyPlan,
    /// VRAM slots streamed expert layers are copied into (empty when nothing streams).
    pub slots: Vec<DeviceBuffer<'a>>,
    /// Alignment of tensor offsets inside a slot ([`slot_offsets`]).
    pub slot_align: u64,
}

impl Layer<'_> {
    /// MoE expert tensors in slot order (gate|up or gate, up; then down); empty if dense.
    pub fn expert_weights(&self) -> Vec<&Weight<'_>> {
        match &self.ffn {
            Ffn::Moe { gate_up, down, .. } => gate_up.weights().into_iter().chain([down]).collect(),
            Ffn::Dense { .. } => Vec::new(),
        }
    }

    /// Whether this layer's experts live in pinned host memory.
    pub fn streamed(&self) -> bool {
        self.expert_weights().first().is_some_and(|w| w.is_host())
    }
}

/// Streamed expert layers are copied into one of this many VRAM slots (two, so M12 can fill
/// one while the other is in use).
pub const N_SLOTS: usize = 2;

/// Byte offset of each tensor inside a slot, aligned for binding as a storage buffer.
pub fn slot_offsets(sizes: &[u64], align: u64) -> (Vec<u64>, u64) {
    let mut offs = Vec::with_capacity(sizes.len());
    let mut at = 0u64;
    for &s in sizes {
        offs.push(at);
        at = (at + s).next_multiple_of(align);
    }
    (offs, at)
}

/// M11 residency decision: which MoE expert layers stay in pinned host memory so that the
/// model plus `reserve` bytes (KV cache, scratch) fit the VRAM budget. Everything else is
/// resident. Expert layers are the only candidates: they are ~94% of Qwen3-30B-A3B, and a
/// batch-1 token only touches 8 of 128 experts, so streaming them costs the least.
#[derive(Debug, Clone, Default)]
pub struct ResidencyPlan {
    /// Layer indices whose expert tensors stream, ascending.
    pub streamed: Vec<u32>,
    pub resident_bytes: u64,
    pub streamed_bytes: u64,
    /// Size of one VRAM slot (largest streamed layer, with alignment).
    pub slot_bytes: u64,
}

impl ResidencyPlan {
    pub fn compute(cfg: &ModelConfig, g: &GgufFile, free: u64, reserve: u64, align: u64) -> Result<Self> {
        let size = |name: &str| g.tensor(name).and_then(TensorInfo::bytes).unwrap_or(0);
        let total: u64 = g.tensors.iter().filter_map(TensorInfo::bytes).sum();
        let need = total + reserve;
        if need <= free {
            return Ok(Self { resident_bytes: total, ..Default::default() });
        }
        ensure!(cfg.arch == Arch::Qwen3Moe, "weights ({}) + reserve ({}) exceed the VRAM budget ({} free) and only MoE expert layers can stream", fmt_bytes(total), fmt_bytes(reserve), fmt_bytes(free));
        // Per-layer expert bytes and slot size.
        let layers: Vec<(u32, u64, u64)> = (0..cfg.n_layer)
            .map(|i| {
                let p = |s: &str| format!("blk.{i}.{s}.weight");
                let parts = [size(&p("ffn_gate_exps")), size(&p("ffn_up_exps")), size(&p("ffn_down_exps"))];
                // The fused gate|up is one tensor in the slot.
                let (_, slot) = slot_offsets(&[parts[0] + parts[1], parts[2]], align);
                (i, parts.iter().sum::<u64>(), slot)
            })
            .collect();
        // M12: spread the streamed layers evenly through the network, so each copy has the
        // compute of the layers in between to hide behind (and two slots suffice). Use the
        // smallest count that fits.
        let n_layer = layers.len();
        let mut last = 0;
        for n in 1..=n_layer {
            let pick: Vec<usize> = (0..n).map(|j| ((2 * j + 1) * n_layer) / (2 * n)).collect();
            let freed: u64 = pick.iter().map(|&i| layers[i].1).sum();
            let slot = pick.iter().map(|&i| layers[i].2).max().unwrap_or(0);
            last = need - freed + slot * N_SLOTS as u64;
            if last <= free {
                let streamed = pick.iter().map(|&i| layers[i].0).collect();
                return Ok(Self { streamed, resident_bytes: total - freed, streamed_bytes: freed, slot_bytes: slot });
            }
        }
        bail!(
            "even with every expert layer streamed, the rest of the model + slots + reserve ({}) exceeds the VRAM budget ({} free)",
            fmt_bytes(last),
            fmt_bytes(free)
        )
    }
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
    /// A VRAM weight buffer or (M11) a pinned host one.
    fn alloc(&self, len: u64, host: bool, what: &str) -> Result<WeightBuf<'a>> {
        ensure!(
            len <= self.max_alloc,
            "{what}: {len} bytes exceeds maxMemoryAllocationSize {} (tensor splitting not implemented yet)",
            self.max_alloc
        );
        // F32 vectors (norms) may be shorter than a block; pad allocations to 16 bytes.
        let len = len.next_multiple_of(16);
        Ok(if host {
            WeightBuf::Host(HostBuffer::pinned(self.ctx, len).with_context(|| format!("pin {what}"))?)
        } else {
            WeightBuf::Device(DeviceBuffer::new_class(self.ctx, len, MemClass::Weights).with_context(|| format!("load {what}"))?)
        })
    }

    /// Copy `len` bytes of tensor `t` from `src` into `buf` at `dst`.
    fn fill(&self, buf: &mut WeightBuf<'a>, t: &TensorInfo, src: u64, dst: u64, len: u64) -> Result<()> {
        match buf {
            WeightBuf::Host(h) => self.g.read_range(t, src, &mut h.bytes_mut()[dst as usize..(dst + len) as usize]),
            WeightBuf::Device(d) => {
                const CHUNK: u64 = 64 << 20;
                let mut tmp = vec![0u8; CHUNK.min(len) as usize];
                let mut off = 0;
                while off < len {
                    let n = CHUNK.min(len - off) as usize;
                    self.g.read_range(t, src + off, &mut tmp[..n])?;
                    self.sub.upload_at(d, dst + off, &tmp[..n])?;
                    off += n as u64;
                }
                Ok(())
            }
        }
    }

    fn load(&mut self, name: &str) -> Result<Weight<'a>> {
        self.load_to(name, false)
    }

    fn load_to(&mut self, name: &str, host: bool) -> Result<Weight<'a>> {
        let t = self.g.tensor(name).with_context(|| format!("missing tensor {name}"))?.clone();
        let q = qtype(&t)?;
        let k = t.dims[0] as u32;
        let n = t.dims.get(1).copied().unwrap_or(1) as u32;
        let experts = t.dims.get(2).copied().unwrap_or(1) as u32;
        let len = t.bytes().context("tensor size")?;
        let mut buf = self.alloc(len, host, name)?;
        self.fill(&mut buf, &t, 0, 0, len)?;
        self.bytes += len;
        Ok(Weight { q, buf, k, n, experts, bytes: len })
    }

    /// Load gate + up, concatenated per expert when their types and shapes match.
    fn load_gate_up(&mut self, gate: &str, up: &str, host: bool) -> Result<GateUp<'a>> {
        let tg = self.g.tensor(gate).with_context(|| format!("missing tensor {gate}"))?.clone();
        let tu = self.g.tensor(up).with_context(|| format!("missing tensor {up}"))?.clone();
        let (lg, lu) = (tg.bytes().context("tensor size")?, tu.bytes().context("tensor size")?);
        if tg.ggml_type != tu.ggml_type || tg.dims != tu.dims || lg + lu > self.max_alloc {
            return Ok(GateUp::Separate { gate: self.load_to(gate, host)?, up: self.load_to(up, host)? });
        }
        let q = qtype(&tg)?;
        let k = tg.dims[0] as u32;
        let n = tg.dims.get(1).copied().unwrap_or(1) as u32;
        let experts = tg.dims.get(2).copied().unwrap_or(1) as u32;
        let per = lg / experts as u64; // bytes of one expert's matrix
        let mut buf = self.alloc(lg + lu, host, &format!("{gate} + {up}"))?;
        for e in 0..experts as u64 {
            for (i, t) in [&tg, &tu].into_iter().enumerate() {
                self.fill(&mut buf, t, e * per, e * 2 * per + i as u64 * per, per)?;
            }
        }
        self.bytes += lg + lu;
        Ok(GateUp::Fused(Weight { q, buf, k, n: 2 * n, experts, bytes: lg + lu }))
    }
}

impl<'a> Model<'a> {
    /// Load the model, keeping `reserve` bytes of the VRAM budget free for the session (KV
    /// cache, scratch; see [`crate::Session::vram_estimate`]). MoE expert layers that do not
    /// fit go to pinned host memory ([`ResidencyPlan`]).
    pub fn load(ctx: &'a DeviceContext, g: &GgufFile, reserve: u64) -> Result<Self> {
        let cfg = ModelConfig::from_gguf(g)?;
        let free = ctx.memory.budget().saturating_sub(ctx.memory.used());
        let align = ctx.properties.limits.min_storage_buffer_offset_alignment.max(256);
        let plan = ResidencyPlan::compute(&cfg, g, free, reserve, align)?;
        if !plan.streamed.is_empty() {
            log::info!(
                "residency: {} of {} expert layers stream from pinned host memory ({} host, {} resident, {} × {} slots)",
                plan.streamed.len(),
                cfg.n_layer,
                fmt_bytes(plan.streamed_bytes),
                fmt_bytes(plan.resident_bytes),
                N_SLOTS,
                fmt_bytes(plan.slot_bytes)
            );
        }
        let sub = Submitter::new(ctx)?;
        let mut l = Loader { ctx, sub: &sub, g, bytes: 0, max_alloc: ctx.max_memory_allocation_size() };
        let t0 = Instant::now();
        let mut slots = Vec::new();
        for _ in 0..if plan.streamed.is_empty() { 0 } else { N_SLOTS } {
            slots.push(DeviceBuffer::new_shared(ctx, plan.slot_bytes, MemClass::Staging).context("expert slot")?);
        }
        let token_embd = l.load("token_embd.weight")?;
        let output_norm = l.load("output_norm.weight")?;
        // Tied embeddings fall back to token_embd (not the case for the Qwen3 test models).
        let output = l.load("output.weight").or_else(|_| l.load("token_embd.weight"))?;
        let mut layers = Vec::with_capacity(cfg.n_layer as usize);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}.weight");
            let host = plan.streamed.contains(&i);
            let ffn = match cfg.arch {
                Arch::Qwen3 => Ffn::Dense {
                    gate_up: l.load_gate_up(&p("ffn_gate"), &p("ffn_up"), false)?,
                    down: l.load(&p("ffn_down"))?,
                },
                Arch::Qwen3Moe => Ffn::Moe {
                    router: l.load(&p("ffn_gate_inp"))?,
                    gate_up: l.load_gate_up(&p("ffn_gate_exps"), &p("ffn_up_exps"), host)?,
                    down: l.load_to(&p("ffn_down_exps"), host)?,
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
        Ok(Self { cfg, token_embd, layers, output_norm, output, weight_bytes, plan, slots, slot_align: align })
    }

    /// Every (type, n, k) the forward pass runs through `gemv_q`, for tuned pipelines.
    pub fn gemv_shapes(&self) -> Vec<(QType, u32, u32)> {
        let mut v = vec![(self.output.q, self.output.n, self.output.k)];
        for l in &self.layers {
            for w in [&l.q, &l.k, &l.v, &l.o] {
                v.push((w.q, w.n, w.k));
            }
            match &l.ffn {
                Ffn::Dense { gate_up, down } => {
                    for w in gate_up.weights().into_iter().chain([down]) {
                        v.push((w.q, w.n, w.k));
                    }
                }
                Ffn::Moe { router, gate_up, down } => {
                    for w in gate_up.weights().into_iter().chain([router, down]) {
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

#[cfg(test)]
mod tests {
    use super::slot_offsets;

    #[test]
    fn slot_layout_aligned() {
        let (offs, total) = slot_offsets(&[1000, 300, 256], 256);
        assert_eq!(offs, vec![0, 1024, 1536]);
        assert_eq!(total, 1792);
        assert_eq!(slot_offsets(&[], 256), (vec![], 0));
    }
}
