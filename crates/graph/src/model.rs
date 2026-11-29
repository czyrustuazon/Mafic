//! Model description + device weights for the Qwen3 family (`qwen3` dense, `qwen3moe`).
//! Loading reads each GGUF tensor from disk and uploads it to its own device buffer.

use anyhow::{bail, ensure, Context, Result};
use std::time::Instant;

use vulkan_llm_gguf::{GgmlType, GgufFile, TensorInfo};
use vulkan_llm_kernels::ops::EMAP_COLD;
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
    /// M13: this MoE layer's cold experts (None: all experts in VRAM).
    pub cold: Option<ColdExperts<'a>>,
}

/// M13 per-expert residency of one MoE layer. The layer's expert weights ([`Ffn::Moe`]) are
/// a VRAM **pool** of `pool` experts; the other experts live in pinned host memory, one
/// buffer per expert tensor (slot order) with `entries` = cold + spare expert entries of
/// `strides[i]` bytes each. Which expert sits where is the session's business (it swaps hot
/// cold experts into the pool); `init_map` is the load-time placement as expert-map entries
/// (pool index, or [`EMAP_COLD`] | host entry).
pub struct ColdExperts<'a> {
    pub host: Vec<HostBuffer<'a>>,
    pub strides: Vec<u64>,
    pub pool: u32,
    pub entries: u32,
    pub init_map: Vec<u32>,
}

pub struct Model<'a> {
    pub cfg: ModelConfig,
    pub token_embd: Weight<'a>,
    pub layers: Vec<Layer<'a>>,
    pub output_norm: Weight<'a>,
    pub output: Weight<'a>,
    pub weight_bytes: u64,
    /// M13: how many experts per MoE layer live in pinned host memory.
    pub plan: ResidencyPlan,
    /// VRAM slots a layer's cold experts are copied into for long chunks (prefill), so the
    /// GEMM reads them from VRAM (empty when everything is resident).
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

    /// Whether some of this layer's experts live in pinned host memory.
    pub fn streamed(&self) -> bool {
        self.cold.is_some()
    }
}

/// Cold experts are copied into one of this many VRAM slots for long chunks (two, so M12
/// can fill one while the other is in use).
pub const N_SLOTS: usize = 2;

/// Spare host entries per partially resident layer: the most experts one rebalance round can
/// swap into that layer's pool (the demoted experts go to spares first).
pub const COLD_SPARES: u32 = 4;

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

/// M13 residency decision: how many experts of **every** MoE layer live in pinned host memory
/// so that the model plus `reserve` bytes (KV cache, scratch) fit the VRAM budget. Expert
/// weights are the only candidates (~94% of Qwen3-30B-A3B). Experts, not whole layers, are
/// the unit because routing is skewed: on real text the top quarter of a layer's experts take
/// ~70–80% of its selections, so a VRAM pool of each layer's hot experts serves most tokens
/// and only the rare cold ones cross PCIe (`vulkan-llm-route-stats`; the session keeps the
/// pools hot by swapping). The cold count is the same for every layer.
#[derive(Debug, Clone, Default)]
pub struct ResidencyPlan {
    /// Cold experts per MoE layer (0: everything resident).
    pub cold: u32,
    /// Spare host entries per layer ([`COLD_SPARES`]).
    pub spares: u32,
    pub resident_bytes: u64,
    /// Pinned host bytes (cold experts + spares, all layers).
    pub streamed_bytes: u64,
    /// Size of one VRAM slot: one layer's host entries (all expert tensors, aligned).
    pub slot_bytes: u64,
}

/// One MoE layer's expert tensors in slot order (fused gate|up when the loader fuses them,
/// else gate, up; then down): (tensor names, bytes of one expert).
fn expert_tensors(g: &GgufFile, layer: u32, n_expert: u32, max_alloc: u64) -> Result<Vec<(Vec<String>, u64)>> {
    let p = |s: &str| format!("blk.{layer}.{s}.weight");
    let t = |name: &str| g.tensor(name).with_context(|| format!("missing tensor {name}"));
    let (gate, up, down) = (t(&p("ffn_gate_exps"))?, t(&p("ffn_up_exps"))?, t(&p("ffn_down_exps"))?);
    let per = |t: &TensorInfo| -> Result<u64> { Ok(t.bytes().context("tensor size")? / n_expert as u64) };
    let mut v = Vec::new();
    if gate_up_fusable(gate, up, max_alloc) {
        v.push((vec![gate.name.clone(), up.name.clone()], per(gate)? + per(up)?));
    } else {
        v.push((vec![gate.name.clone()], per(gate)?));
        v.push((vec![up.name.clone()], per(up)?));
    }
    v.push((vec![down.name.clone()], per(down)?));
    Ok(v)
}

/// Gate and up are concatenated per expert when their types and shapes match.
fn gate_up_fusable(gate: &TensorInfo, up: &TensorInfo, max_alloc: u64) -> bool {
    let size = |t: &TensorInfo| t.bytes().unwrap_or(u64::MAX / 4);
    gate.ggml_type == up.ggml_type && gate.dims == up.dims && size(gate) + size(up) <= max_alloc
}

impl ResidencyPlan {
    pub fn compute(cfg: &ModelConfig, g: &GgufFile, free: u64, reserve: u64, align: u64, max_alloc: u64) -> Result<Self> {
        let total: u64 = g.tensors.iter().filter_map(TensorInfo::bytes).sum();
        let need = total + reserve;
        if need <= free {
            return Ok(Self { resident_bytes: total, ..Default::default() });
        }
        ensure!(cfg.arch == Arch::Qwen3Moe, "weights ({}) + reserve ({}) exceed the VRAM budget ({} free) and only MoE expert layers can stream", fmt_bytes(total), fmt_bytes(reserve), fmt_bytes(free));
        let strides: Vec<Vec<u64>> = (0..cfg.n_layer)
            .map(|i| Ok(expert_tensors(g, i, cfg.n_expert, max_alloc)?.into_iter().map(|t| t.1).collect()))
            .collect::<Result<_>>()?;
        let per_expert: u64 = strides.iter().flatten().sum(); // one expert of every layer
        let spares = COLD_SPARES;
        let mut last = 0;
        for cold in 1..cfg.n_expert {
            let entries = (cold + spares) as u64;
            let slot = strides.iter().map(|s| slot_offsets(&s.iter().map(|b| b * entries).collect::<Vec<_>>(), align).1).max().unwrap_or(0);
            let freed = per_expert * cold as u64;
            last = need - freed + slot * N_SLOTS as u64;
            if last <= free {
                return Ok(Self { cold, spares, resident_bytes: total - freed, streamed_bytes: per_expert * entries, slot_bytes: slot });
            }
        }
        bail!(
            "even with all but one expert per layer in host memory, the rest of the model + slots + reserve ({}) exceeds the VRAM budget ({} free)",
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
        if !gate_up_fusable(&tg, &tu, self.max_alloc) {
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

    /// M13: a partially resident MoE layer. Experts `0 .. E - cold` go to the VRAM pool (one
    /// CONCURRENT buffer per expert tensor, so the transfer queue can swap entries), the last
    /// `cold` to pinned host memory, which also gets `spares` free entries.
    fn load_moe_split(&mut self, layer: u32, n_expert: u32, cold: u32, spares: u32) -> Result<(GateUp<'a>, Weight<'a>, ColdExperts<'a>)> {
        let pool = n_expert - cold;
        let entries = cold + spares;
        let tensors = expert_tensors(self.g, layer, n_expert, self.max_alloc)?;
        let (mut weights, mut host, mut strides) = (Vec::new(), Vec::new(), Vec::new());
        for (names, stride) in &tensors {
            let infos: Vec<TensorInfo> = names.iter().map(|n| self.g.tensor(n).cloned().with_context(|| format!("missing tensor {n}"))).collect::<Result<_>>()?;
            let t0 = &infos[0];
            ensure!(stride % 4 == 0, "{}: expert stride {stride} not 4-byte aligned", t0.name);
            let mut pbuf = WeightBuf::Device(DeviceBuffer::new_shared(self.ctx, stride * pool as u64, MemClass::Weights).with_context(|| format!("pool {}", t0.name))?);
            let mut hbuf = WeightBuf::Host(HostBuffer::pinned(self.ctx, stride * entries as u64).with_context(|| format!("pin {}", t0.name))?);
            let per = stride / infos.len() as u64; // fused: gate | up halves
            for e in 0..n_expert {
                let (buf, idx) = if e < pool { (&mut pbuf, e) } else { (&mut hbuf, e - pool) };
                for (i, t) in infos.iter().enumerate() {
                    self.fill(buf, t, e as u64 * per, idx as u64 * stride + i as u64 * per, per)?;
                }
            }
            self.bytes += stride * n_expert as u64;
            let n = t0.dims.get(1).copied().unwrap_or(1) as u32 * infos.len() as u32;
            weights.push(Weight { q: qtype(t0)?, buf: pbuf, k: t0.dims[0] as u32, n, experts: pool, bytes: stride * pool as u64 });
            let WeightBuf::Host(h) = hbuf else { unreachable!() };
            host.push(h);
            strides.push(*stride);
        }
        let down = weights.pop().context("no down tensor")?;
        let gate_up = if weights.len() == 1 {
            GateUp::Fused(weights.pop().unwrap())
        } else {
            let up = weights.pop().unwrap();
            GateUp::Separate { gate: weights.pop().unwrap(), up }
        };
        let init_map = (0..n_expert).map(|e| if e < pool { e } else { EMAP_COLD | (e - pool) }).collect();
        Ok((gate_up, down, ColdExperts { host, strides, pool, entries, init_map }))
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
        let max_alloc = ctx.max_memory_allocation_size();
        let plan = ResidencyPlan::compute(&cfg, g, free, reserve, align, max_alloc)?;
        if plan.cold > 0 {
            log::info!(
                "residency: {} of {} experts per layer in pinned host memory (+{} spares; {} host, {} resident, {} × {} slots)",
                plan.cold,
                cfg.n_expert,
                plan.spares,
                fmt_bytes(plan.streamed_bytes),
                fmt_bytes(plan.resident_bytes),
                N_SLOTS,
                fmt_bytes(plan.slot_bytes)
            );
        }
        let sub = Submitter::new(ctx)?;
        let mut l = Loader { ctx, sub: &sub, g, bytes: 0, max_alloc };
        let t0 = Instant::now();
        let mut slots = Vec::new();
        for _ in 0..if plan.cold == 0 { 0 } else { N_SLOTS } {
            slots.push(DeviceBuffer::new_shared(ctx, plan.slot_bytes, MemClass::Staging).context("expert slot")?);
        }
        let token_embd = l.load("token_embd.weight")?;
        let output_norm = l.load("output_norm.weight")?;
        // Tied embeddings fall back to token_embd (not the case for the Qwen3 test models).
        let output = l.load("output.weight").or_else(|_| l.load("token_embd.weight"))?;
        let mut layers = Vec::with_capacity(cfg.n_layer as usize);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}.weight");
            let mut cold = None;
            let ffn = match cfg.arch {
                Arch::Qwen3 => Ffn::Dense {
                    gate_up: l.load_gate_up(&p("ffn_gate"), &p("ffn_up"), false)?,
                    down: l.load(&p("ffn_down"))?,
                },
                Arch::Qwen3Moe if plan.cold > 0 => {
                    let router = l.load(&p("ffn_gate_inp"))?;
                    let (gate_up, down, c) = l.load_moe_split(i, cfg.n_expert, plan.cold, plan.spares)?;
                    cold = Some(c);
                    Ffn::Moe { router, gate_up, down }
                }
                Arch::Qwen3Moe => Ffn::Moe {
                    router: l.load(&p("ffn_gate_inp"))?,
                    gate_up: l.load_gate_up(&p("ffn_gate_exps"), &p("ffn_up_exps"), false)?,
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
                cold,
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
