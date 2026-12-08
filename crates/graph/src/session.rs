//! M7 graph executor: a static layer loop recorded into **one command buffer per forward
//! call** (a prefill chunk or one decode token). Pipelines are built once ([`Ops`]);
//! descriptor sets are recycled per call; the KV cache lives on the device.
//!
//! The recorded graph depends only on the chunk length: token ids and positions are read
//! from buffers (embedding, RoPE, KV store, attention), so the single-token decode command
//! buffer is recorded **once** and resubmitted every step ([`Session::decode_greedy`]).
//! Greedy decode picks the next token on the GPU and reads back 4 bytes; full logits are
//! copied to host memory only when asked for ([`Session::forward`]).
//!
//! Buffer layouts (f32): activations `[T][dim]`; KV cache per layer `[ctx][kv_heads][head_dim]`.

use anyhow::{ensure, Result};
use std::time::Instant;

use mafic_kernels::ops::{moe_group_words, q8_bytes, q8_scale_bytes, rope_table, EMap, EPass, GemvConfigs, Ops, XIn, EMAP_COLD};
use mafic_kernels::profile::KernelProfiles;
use mafic_runtime::{
    AsRange, BufferRange, CopyQueue, DescriptorArena, DeviceBuffer, DeviceContext, HostBuffer, MemClass, Recorder, Timeline,
    Submitter,
};

use crate::model::{slot_offsets, Ffn, GateUp, Model, Weight};
use mafic_kernels::quant::QType;

pub struct SessionConfig {
    /// KV cache length per sequence (max positions).
    pub ctx_len: u32,
    /// Independent sequences (each its own KV region): batched decode / multi-prompt prefill.
    pub n_seq: u32,
    /// Max tokens per forward call; longer prompts are fed in chunks.
    pub max_batch: u32,
    /// Run prefill GEMMs on tensor cores (f16 inputs, f32 accumulate) when the device
    /// supports cooperative matrices; false = scalar FP32 everywhere (exact-reference checks).
    pub coopmat: bool,
    /// M13: f16 KV cache (half the VRAM; values rounded to f16, attention math in f32).
    /// false = f32 cache (exact-reference checks).
    pub kv_f16: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self { ctx_len: 4096, n_seq: 1, max_batch: 2048, coopmat: true, kv_f16: true }
    }
}

/// MoE FFNs run over sub-chunks of at most this many rows, so the expert scratch (slots ×
/// expert FFN width, slots × dim) stops growing with the prefill chunk (`max_batch`).
/// Each sub-chunk re-reads every routed expert's weights, so smaller is slower: 30B at a
/// 16 GB cap, 2048-token chunks, B=64 prefill 4191 tok/s at 512, 4668 at 1024, 4926 at 2048
/// (2048 costs one more cold expert per layer than 512; decode unchanged).
const MOE_CHUNK: u32 = 2048;

/// Forward calls of more rows than this submit once per layer ([`Recorder::flush`]), so a
/// slow GPU stays under the OS GPU timeout (Windows TDR: 2 s per submission). Discrete GPUs:
/// prefill chunks only (decode keeps one submission per step). Integrated GPUs: every
/// multi-row call (the 680M takes ~0.9 s per Qwen3-8B decode step at B=16, ~1.8 s at 32).
fn flush_min_rows(ctx: &DeviceContext) -> u32 {
    let min = if ctx.properties.device_type == ash::vk::PhysicalDeviceType::INTEGRATED_GPU { 1 } else { 64 };
    log::debug!("per-layer submissions above {min} rows");
    min
}

/// MOE_CHUNK, overridable with MAFIC_MOE_CHUNK (tests: force sub-chunking on short prompts).
fn moe_chunk() -> u32 {
    std::env::var("MAFIC_MOE_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|&v: &u32| v > 0).unwrap_or(MOE_CHUNK)
}

/// Scratch and KV sizes for a model under a session config (shared by
/// [`Session::vram_estimate`] and [`Session::new`]).
struct ScratchSizes {
    /// Rows per chunk, and rows per MoE sub-chunk.
    t: u64,
    mt: u64,
    /// MoE slots per sub-chunk; FFN activation columns.
    slots: u64,
    ffn_cols: u64,
    /// MoE int8 GEMV input values per sub-chunk (max of gate|up and down inputs; 0 without MoE).
    q8_vals: u64,
    /// Attention scores scratch, floats.
    scores: u64,
    /// One layer's K (or V) cache, bytes.
    kv_layer_bytes: u64,
}

impl ScratchSizes {
    fn of(c: &crate::ModelConfig, cfg: &SessionConfig) -> Self {
        let t = cfg.max_batch as u64;
        let mt = t.min(moe_chunk() as u64);
        let slots = mt * c.n_expert_used.max(1) as u64;
        let ffn_cols = (t * c.ffn as u64).max(slots * c.expert_ffn as u64);
        let scores = Ops::attention_scratch_session(cfg.max_batch, cfg.n_seq, c.n_head, c.n_kv_head, c.head_dim, cfg.ctx_len);
        let kv_layer_bytes = cfg.n_seq as u64 * cfg.ctx_len as u64 * c.kv_dim() as u64 * if cfg.kv_f16 { 2 } else { 4 };
        let q8_vals = if c.n_expert > 0 { (mt * c.dim as u64).max(slots * c.expert_ffn as u64) } else { 0 };
        Self { t, mt, slots, ffn_cols, q8_vals, scores, kv_layer_bytes }
    }
}

struct Scratch<'a> {
    x: DeviceBuffer<'a>,
    q: DeviceBuffer<'a>,
    k: DeviceBuffer<'a>,
    v: DeviceBuffer<'a>,
    attn: DeviceBuffer<'a>,
    scores: DeviceBuffer<'a>,
    gate: DeviceBuffer<'a>,
    up: DeviceBuffer<'a>,
    /// MoE: router logits `[T][E]`, expert outputs `[T*k][dim]`, ids/weights `[T*k]`.
    router_logits: DeviceBuffer<'a>,
    expert_out: DeviceBuffer<'a>,
    expert_ids: DeviceBuffer<'a>,
    expert_w: DeviceBuffer<'a>,
    /// MoE prefill: slots grouped by expert (counts | offsets | slot ids).
    groups: DeviceBuffer<'a>,
    /// Normed activations for the GEMM (prefill) path.
    h: DeviceBuffer<'a>,
    /// MoE int8 GEMV input: packed int8 values and (scale, sum) per 32 (`Ops::quant_q8`).
    xq: DeviceBuffer<'a>,
    xd: DeviceBuffer<'a>,
    /// Last token's logits (device-local).
    logits: DeviceBuffer<'a>,
}

struct Capture<'a> {
    hidden: HostBuffer<'a>,
    ids: HostBuffer<'a>,
    /// Tokens in the last captured chunk.
    t: usize,
}

/// Everything a recorded forward pass references (kept apart from the recorders so a
/// recorder can be borrowed mutably while the graph is borrowed immutably).
struct Graph<'a, 'm> {
    model: &'m Model<'a>,
    ops: Ops<'a>,
    /// Chunks of more rows than this submit once per layer ([`flush_min_rows`]).
    flush_min_rows: u32,
    cfg: SessionConfig,
    k_cache: Vec<DeviceBuffer<'a>>,
    v_cache: Vec<DeviceBuffer<'a>>,
    rope: DeviceBuffer<'a>,
    s: Scratch<'a>,
    /// Host-visible inputs (written by the CPU before each submit).
    tokens: HostBuffer<'a>,
    positions: HostBuffer<'a>,
    /// Per-row KV base row (sequence × ctx_len).
    kv_base: HostBuffer<'a>,
    /// Host readback: full logits (only when requested) and the GPU argmax.
    logits_host: HostBuffer<'a>,
    next: HostBuffer<'a>,
    capture: Option<Capture<'a>>,
    /// M13 (models with cold experts): the expert maps the MoE kernels read, `[layer]` at
    /// `emap_stride` bytes each (written by the host between submits), and every MoE
    /// layer's routed expert ids of the last call, `[layer][max_batch * k]`.
    emap: Option<HostBuffer<'a>>,
    emap_stride: u64,
    route_ids: Option<HostBuffer<'a>>,
}

/// M13 placement of one partially resident MoE layer's experts (host-side truth; mirrored
/// into the GPU map after every change).
struct LayerRes {
    /// Logical expert → map entry (pool index, or EMAP_COLD | host entry).
    map: Vec<u32>,
    /// Pool index → logical expert.
    pool_owner: Vec<u32>,
    /// Free host entries.
    free: Vec<u32>,
    /// Decayed selection counts per logical expert.
    score: Vec<f32>,
}

/// M13: one expert swap in layer `li`: cold expert `e` (host entry `h`) is promoted into
/// pool entry `p`, whose owner `v` is demoted to host entry `spare`.
#[derive(Debug, Clone, Copy)]
struct Swap {
    li: usize,
    e: u32,
    v: u32,
    p: u32,
    h: u32,
    spare: u32,
}

#[derive(Debug, Clone, Copy)]
enum SwapStage {
    /// Victims being copied to their spare host entries.
    Evicting,
    /// Promoted experts being copied into the freed pool entries.
    Filling,
}

/// A swap batch in flight: its stage and the copy timeline value that completes it.
struct PendingSwaps {
    swaps: Vec<Swap>,
    stage: SwapStage,
    value: u64,
}

/// Swap statistics since the session started (`swap_ms`: host time spent on swaps,
/// including waits; `swaps` counts completed swaps).
#[derive(Debug, Default, Clone, Copy)]
pub struct ResidencyStats {
    pub swaps: u64,
    pub swap_bytes: u64,
    pub swap_ms: f64,
}

pub struct Session<'a, 'm> {
    ctx: &'a DeviceContext,
    g: Graph<'a, 'm>,
    /// Per-call recorder (prefill chunks, logits requests, captures).
    rec: Recorder<'a>,
    arena: DescriptorArena<'a>,
    /// Single-token greedy decode, recorded once and resubmitted.
    dec_rec: Recorder<'a>,
    dec_arena: DescriptorArena<'a>,
    /// The reusable decode command buffer is recorded (Some), and whether it copies logits.
    dec_ready: Option<bool>,
    /// M12: transfer-queue copies of streamed expert layers (None without a dedicated
    /// transfer family: copies then run inline on the compute queue) and the compute
    /// stream's timeline, signalled at each split.
    copyq: Option<CopyQueue<'a>>,
    csem: Timeline<'a>,
    /// M13: per layer, the placement of its experts (None: all resident).
    res: Vec<Option<LayerRes>>,
    pub res_stats: ResidencyStats,
    /// M13: the swap batch in flight (async swaps).
    pending: Option<PendingSwaps>,
    /// Unlimited swap batches left in the settle after a prefill (0: per-call cap).
    settling: usize,
    /// Next position to fill in sequence 0 (single-sequence API).
    pub pos: u32,
    seq_pos: Vec<u32>,
    /// GPU time of the last forward call, ns.
    pub last_gpu_ns: Option<f64>,
    /// Host-side breakdown of the last forward call, ms: (record, submit+wait, readback).
    pub last_host_ms: (f64, f64, f64),
}

/// Chunks of at least this many tokens run the dense projections (and the LM head) as a
/// GEMM. Since the tensor-core GEMM splits K for small m, 4 rows already beat the batched
/// GEMV, which unpacks every weight once per column: 8B decode at full VRAM B=8 217 → 463
/// tok/s, B=16 234 → 876, B=4 199 → 245 (threshold 24 → 4, 4090; at 2 rows the GEMV wins).
const GEMM_MIN_TOKENS: u32 = 4;
/// Without tensor cores (`--no-coopmat`, or no cooperative matrices) the dense GEMM is the
/// scalar one, which has no split-K and loses to the GEMV below ~24 rows.
const GEMM_MIN_TOKENS_SCALAR: u32 = 24;
/// MoE expert projections switch to the grouped GEMM at this many tokens (and only when the
/// dense path is a GEMM too). Below it most experts see one or two slots, so grouped tiles
/// are mostly padding and the per-slot GEMV is faster.
const MOE_GEMM_MIN_TOKENS: u32 = 16;
/// With the int8 MoE GEMV (tensor-core sessions on devices with accelerated int8 dot
/// products) it runs from MOE_DOT_MIN_TOKENS up to this, the grouped GEMM above. 30B, full
/// VRAM, 4090 decode tok/s, f32 per-slot GEMV / int8 / grouped GEMM: B=4 313/307/232,
/// B=5 350/361/277, B=8 436/504/388, B=32 616/1113/992, B=48 638/1268/1282,
/// B=64 657/1393/1565. Below 5 there is too little expert reuse to pay for quantizing x.
const MOE_GEMM_MIN_TOKENS_DOT: u32 = 48;
const MOE_DOT_MIN_TOKENS: u32 = 5;

fn env_u32(var: &str, default: u32) -> u32 {
    std::env::var(var).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Dense GEMM threshold, overridable with MAFIC_GEMM_MIN for experiments.
pub fn gemm_min_tokens(coopmat: bool) -> u32 {
    env_u32("MAFIC_GEMM_MIN", if coopmat { GEMM_MIN_TOKENS } else { GEMM_MIN_TOKENS_SCALAR })
}

/// MoE GEMM threshold (higher when the int8 MoE GEMV covers the range below it),
/// overridable with MAFIC_MOE_GEMM_MIN.
fn moe_gemm_min_tokens(dot: bool) -> u32 {
    env_u32("MAFIC_MOE_GEMM_MIN", if dot { MOE_GEMM_MIN_TOKENS_DOT } else { MOE_GEMM_MIN_TOKENS })
}

/// Smallest batch for the int8 MoE GEMV, overridable with MAFIC_MOE_DOT_MIN.
fn moe_dot_min_tokens() -> u32 {
    env_u32("MAFIC_MOE_DOT_MIN", MOE_DOT_MIN_TOKENS)
}

/// Batched-decode MoE projections below the MoE GEMM threshold use the int8 grouped GEMV
/// (`Ops::gemv_dot_grouped`: x quantized to int8 once, weights unpacked once per expert tile)
/// on tensor-core sessions; MAFIC_MOE_DOT=0 keeps the f32 per-slot GEMV (A/B). The exact
/// path (no tensor cores) never uses it.
fn moe_dot_enabled() -> bool {
    env_u32("MAFIC_MOE_DOT", 1) != 0
}

/// M13: chunks of at least this many tokens copy a partially resident layer's cold experts
/// into a VRAM slot (transfer queue, overlapped); shorter ones read the cold experts they
/// route to in place from pinned memory. Once the pools hold each layer's hot experts, even
/// a 64-row decode step touches few cold ones (30B at a 16 GB cap, B=64: 618 tok/s in place
/// vs 250 copying every cold expert); a 512-token prefill chunk touches most of them (copy
/// 1957 vs in place 1314 tok/s), and a 128-token one is still better in place (1190 vs 490).
const COPY_MIN_TOKENS: u32 = 256;

fn copy_min_tokens() -> u32 {
    std::env::var("MAFIC_COPY_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(COPY_MIN_TOKENS)
}

/// M13: most expert swaps per call (rebalance after each forward call); per layer it is also
/// capped by its free host entries. MAFIC_PROMOTE overrides (0 disables swapping).
const PROMOTE_PER_CALL: usize = 64;
/// Score decay per forward call, and the margin a cold expert's score must beat the
/// weakest pool expert's by to be swapped in (hysteresis against thrashing).
const SCORE_DECAY: f32 = 0.9;
const SWAP_MARGIN: f32 = 1.0;
/// Rebalance rounds after a prefill (each round swaps up to the spares of every layer).
const SETTLE_ROUNDS: usize = 16;

/// Prefills of at least this many sequences settle the pools asynchronously, during the
/// following decode steps; smaller ones settle before returning. A settle batch takes
/// ~30 ms of copies per stage: a B ≥ 8 decode step (≥ 30 ms) hides one stage per step, but a
/// B=1 step (~7 ms) would run several dozen steps on unsettled pools (30B at 16 GB, B=1: TG
/// 137 → 125). Async from B=8: PP 3785 → 4430, B=32 4612 → 5010, TG unchanged.
const ASYNC_SETTLE_MIN_SEQS: usize = 8;

/// Whether a prefill of `seqs` sequences settles synchronously. MAFIC_SYNC_SETTLE=1 / 0
/// forces sync / async.
fn sync_settle(seqs: usize) -> bool {
    match std::env::var("MAFIC_SYNC_SETTLE").ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => seqs < ASYNC_SETTLE_MIN_SEQS,
    }
}

fn promote_per_call() -> usize {
    std::env::var("MAFIC_PROMOTE").ok().and_then(|v| v.parse().ok()).unwrap_or(PROMOTE_PER_CALL)
}

fn f32_buf<'a>(ctx: &'a DeviceContext, floats: u64) -> Result<DeviceBuffer<'a>> {
    DeviceBuffer::new_class(ctx, floats.max(4) * 4, MemClass::Activations)
}

impl<'a, 'm> Session<'a, 'm> {
    /// Device-local bytes [`Session::new`] will allocate for `c` under `cfg` (KV cache,
    /// RoPE table, scratch), so [`Model::load`] can keep them free in the VRAM budget.
    /// Includes a 64 MiB margin for driver alignment.
    pub fn vram_estimate(c: &crate::ModelConfig, cfg: &SessionConfig) -> u64 {
        let z = ScratchSizes::of(c, cfg);
        let kv = 2 * c.n_layer as u64 * z.kv_layer_bytes;
        let rope = cfg.ctx_len as u64 * c.head_dim as u64 / 2 * 8;
        let floats = z.t * c.dim as u64 * 2 // x, h
            + z.t * c.q_dim() as u64 * 2
            + z.t * c.kv_dim() as u64 * 2
            + z.scores
            + 3 * z.ffn_cols
            + z.mt * c.n_expert.max(1) as u64
            + z.slots * c.dim as u64
            + 2 * z.slots
            + moe_group_words(z.slots as u32, c.n_expert.max(1))
            + z.q8_vals / 2 + z.q8_vals / 16
            + c.vocab as u64 * cfg.n_seq as u64;
        kv + rope + floats * 4 + mafic_kernels::ops::SPLITK_SCRATCH_BYTES + (64 << 20)
    }

    pub fn new(ctx: &'a DeviceContext, model: &'m Model<'a>, profiles: &KernelProfiles, cfg: SessionConfig) -> Result<Self> {
        let c = &model.cfg;
        ensure!(cfg.max_batch >= 1 && cfg.ctx_len >= 1, "bad session config");
        let n_seq = cfg.n_seq as usize;
        let t = cfg.max_batch as u64;
        let mut ops = Ops::with_profile(ctx, GemvConfigs::default(), profiles, &model.gemv_shapes())?;
        if !cfg.coopmat {
            ops.disable_coopmat();
        }
        ensure!(cfg.n_seq >= 1, "n_seq must be >= 1");
        ensure!(!cfg.kv_f16 || ctx.storage_f16, "f16 KV cache needs storageBuffer16BitAccess (set SessionConfig.kv_f16 = false)");
        if cfg.kv_f16 {
            ops.enable_kv_f16()?;
        }
        let z = ScratchSizes::of(c, &cfg);
        let kv_bytes = z.kv_layer_bytes;
        let mut k_cache = Vec::with_capacity(c.n_layer as usize);
        let mut v_cache = Vec::with_capacity(c.n_layer as usize);
        for _ in 0..c.n_layer {
            k_cache.push(DeviceBuffer::new_class(ctx, kv_bytes, MemClass::KvCache)?);
            v_cache.push(DeviceBuffer::new_class(ctx, kv_bytes, MemClass::KvCache)?);
        }
        let sub = Submitter::new(ctx)?;
        let table = rope_table(cfg.ctx_len, c.head_dim, c.rope_base);
        let rope = DeviceBuffer::new_class(ctx, (table.len() * 8) as u64, MemClass::Activations)?;
        sub.upload(&rope, bytemuck::cast_slice(&table))?;
        let (slots, ffn_cols) = (z.slots, z.ffn_cols);
        let s = Scratch {
            x: f32_buf(ctx, t * c.dim as u64)?,
            q: f32_buf(ctx, t * c.q_dim() as u64)?,
            k: f32_buf(ctx, t * c.kv_dim() as u64)?,
            v: f32_buf(ctx, t * c.kv_dim() as u64)?,
            attn: f32_buf(ctx, t * c.q_dim() as u64)?,
            scores: f32_buf(ctx, z.scores)?,
            gate: f32_buf(ctx, 2 * ffn_cols)?, // fused gate|up output
            up: f32_buf(ctx, ffn_cols)?,
            router_logits: f32_buf(ctx, z.mt * c.n_expert.max(1) as u64)?,
            expert_out: f32_buf(ctx, slots * c.dim as u64)?,
            expert_ids: f32_buf(ctx, slots)?,
            expert_w: f32_buf(ctx, slots)?,
            groups: f32_buf(ctx, moe_group_words(slots as u32, c.n_expert.max(1)))?,
            h: f32_buf(ctx, t * c.dim as u64)?,
            xq: f32_buf(ctx, z.q8_vals / 2)?,
            xd: f32_buf(ctx, z.q8_vals / 16)?,
            logits: f32_buf(ctx, c.vocab as u64 * cfg.n_seq as u64)?,
        };
        // M13 expert maps (one aligned row per layer) and routed-id logging.
        let align = ctx.properties.limits.min_storage_buffer_offset_alignment.max(4);
        let emap_stride = (c.n_expert.max(1) as u64 * 4).next_multiple_of(align);
        let res: Vec<Option<LayerRes>> = model
            .layers
            .iter()
            .map(|l| {
                l.cold.as_ref().map(|cl| LayerRes {
                    map: cl.init_map.clone(),
                    pool_owner: (0..cl.pool).collect(),
                    // Host entries 0 .. cold hold the cold experts; the rest are spares.
                    free: (c.n_expert - cl.pool..cl.entries).collect(),
                    score: vec![0.0; c.n_expert as usize],
                })
            })
            .collect();
        let (emap, route_ids) = if res.iter().any(Option::is_some) {
            let mut m = HostBuffer::zeroed(ctx, emap_stride * c.n_layer as u64)?;
            for (li, r) in res.iter().enumerate() {
                if let Some(r) = r {
                    m.bytes_mut()[li * emap_stride as usize..][..r.map.len() * 4].copy_from_slice(bytemuck::cast_slice(&r.map));
                }
            }
            (Some(m), Some(HostBuffer::readback(ctx, c.n_layer as u64 * t * c.n_expert_used as u64 * 4)?))
        } else {
            (None, None)
        };
        let g = Graph {
            flush_min_rows: flush_min_rows(ctx),
            model,
            ops,
            k_cache,
            v_cache,
            rope,
            s,
            tokens: HostBuffer::zeroed(ctx, t * 4)?,
            positions: HostBuffer::zeroed(ctx, t * 4)?,
            kv_base: HostBuffer::zeroed(ctx, t * 4)?,
            logits_host: HostBuffer::readback(ctx, c.vocab as u64 * 4 * cfg.n_seq as u64)?,
            next: HostBuffer::readback(ctx, 16.max(4 * cfg.n_seq as u64))?,
            capture: None,
            emap,
            emap_stride,
            route_ids,
            cfg,
        };
        Ok(Self {
            ctx,
            g,
            rec: Recorder::new(ctx)?,
            arena: DescriptorArena::new(ctx),
            dec_rec: Recorder::new(ctx)?,
            dec_arena: DescriptorArena::new(ctx),
            dec_ready: None,
            copyq: CopyQueue::new(ctx)?,
            csem: Timeline::new(ctx)?,
            res,
            res_stats: ResidencyStats::default(),
            pending: None,
            settling: 0,
            pos: 0,
            seq_pos: vec![0; n_seq],
            last_gpu_ns: None,
            last_host_ms: (0.0, 0.0, 0.0),
        })
    }

    /// Copy each layer's residual output (and MoE expert ids) of the next forward chunks
    /// to host memory, readable with [`Self::captured_hidden`] / [`Self::captured_ids`].
    /// While enabled, decode uses the per-call path (the cached one has no copies).
    pub fn enable_capture(&mut self) -> Result<()> {
        let c = &self.g.model.cfg;
        let t = self.g.cfg.max_batch as u64;
        let l = c.n_layer as u64;
        self.g.capture = Some(Capture {
            hidden: HostBuffer::readback(self.ctx, l * t * c.dim as u64 * 4)?,
            ids: HostBuffer::readback(self.ctx, l * t * c.n_expert_used.max(1) as u64 * 4)?,
            t: 0,
        });
        Ok(())
    }

    /// Layer `li` residual output of the last chunk, `[T][dim]`.
    pub fn captured_hidden(&self, li: usize) -> &[f32] {
        let cap = self.g.capture.as_ref().expect("capture not enabled");
        let (t, d) = (self.g.cfg.max_batch as usize, self.g.model.cfg.dim as usize);
        &cap.hidden.as_slice::<f32>()[li * t * d..][..cap.t * d]
    }

    /// Layer `li` selected experts of the last chunk, `[T][k]`.
    pub fn captured_ids(&self, li: usize) -> &[u32] {
        let cap = self.g.capture.as_ref().expect("capture not enabled");
        let (t, k) = (self.g.cfg.max_batch as usize, self.g.model.cfg.n_expert_used.max(1) as usize);
        &cap.ids.as_slice::<u32>()[li * t * k..][..cap.t * k]
    }

    /// Forget every sequence (positions back to 0; KV contents are overwritten as needed).
    pub fn reset(&mut self) {
        self.seq_pos.iter_mut().for_each(|p| *p = 0);
        self.pos = 0;
    }

    /// Forget one sequence.
    pub fn reset_seq(&mut self, seq: u32) {
        self.seq_pos[seq as usize] = 0;
        self.pos = self.seq_pos[0];
    }

    /// Next position to fill in `seq`.
    pub fn seq_pos(&self, seq: u32) -> u32 {
        self.seq_pos[seq as usize]
    }

    pub fn n_seq(&self) -> u32 {
        self.g.cfg.n_seq
    }

    /// Whether prefill GEMMs run on tensor cores (f16 inputs).
    pub fn uses_coopmat(&self) -> bool {
        self.g.ops.uses_coopmat()
    }

    /// KV positions per sequence.
    pub fn ctx_len(&self) -> u32 {
        self.g.cfg.ctx_len
    }

    /// Feed `tokens` to sequence 0 and return the logits of the last one.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_seq(0, tokens)
    }

    /// Feed `tokens` (any length; chunked by `max_batch`) to sequence `seq` and return the
    /// logits of the last one.
    pub fn forward_seq(&mut self, seq: u32, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "no tokens");
        let mut gpu_ns = 0.0;
        self.last_host_ms = (0.0, 0.0, 0.0);
        for chunk in tokens.chunks(self.g.cfg.max_batch as usize) {
            let rows: Vec<(u32, u32)> = chunk.iter().map(|&t| (seq, t)).collect();
            gpu_ns += self.run_chunk(&rows, vec![chunk.len() as u32 - 1], true)?;
        }
        self.last_gpu_ns = Some(gpu_ns);
        if tokens.len() as u32 >= copy_min_tokens() {
            self.settle(SETTLE_ROUNDS, sync_settle(1))?;
        } else {
            self.swap_step()?;
        }
        let t = Instant::now();
        let vocab = self.g.model.cfg.vocab as usize;
        let out = self.g.logits_host.as_slice::<f32>()[..vocab].to_vec();
        self.last_host_ms.2 = t.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }

    /// Prefill several sequences at once (prompts packed into shared chunks, so streamed
    /// weights are copied once per chunk, not once per sequence). Returns each sequence's
    /// greedy next token.
    pub fn prefill_multi(&mut self, prompts: &[(u32, &[u32])]) -> Result<Vec<u32>> {
        let mb = self.g.cfg.max_batch as usize;
        // Attention runs one dispatch per sequence on row slices, so a sequence's first row in
        // a chunk must sit at a storage-buffer-aligned offset of the positions buffer.
        let align = (self.ctx.properties.limits.min_storage_buffer_offset_alignment as usize / 4).max(1);
        let mut next = vec![0u32; prompts.len()];
        let mut gpu_ns = 0.0;
        let mut rows: Vec<(u32, u32)> = Vec::new();
        let mut outs: Vec<(u32, usize)> = Vec::new(); // (row, prompt index)
        let mut flush = |s: &mut Self, rows: &mut Vec<(u32, u32)>, outs: &mut Vec<(u32, usize)>| -> Result<()> {
            if rows.is_empty() {
                return Ok(());
            }
            gpu_ns += s.run_chunk(rows, outs.iter().map(|o| o.0).collect(), false)?;
            let got = s.g.next.as_slice::<u32>();
            for (i, &(_, p)) in outs.iter().enumerate() {
                next[p] = got[i];
            }
            rows.clear();
            outs.clear();
            Ok(())
        };
        for (pi, &(seq, toks)) in prompts.iter().enumerate() {
            ensure!(!toks.is_empty(), "empty prompt for sequence {seq}");
            for (ci, piece) in toks.chunks(mb).enumerate() {
                let start = rows.len().next_multiple_of(align);
                if start + piece.len() > mb || outs.len() == self.g.cfg.n_seq as usize || start != rows.len() {
                    flush(self, &mut rows, &mut outs)?;
                }
                rows.extend(piece.iter().map(|&t| (seq, t)));
                if (ci + 1) * mb >= toks.len() {
                    outs.push((rows.len() as u32 - 1, pi));
                }
            }
        }
        flush(self, &mut rows, &mut outs)?;
        self.last_gpu_ns = Some(gpu_ns);
        self.settle(SETTLE_ROUNDS, sync_settle(prompts.len()))?;
        Ok(next)
    }

    /// One decode step for several sequences at once: `rows` = (sequence, token), each
    /// sequence at most once. Returns the greedy next token per row.
    pub fn decode_batch(&mut self, rows: &[(u32, u32)]) -> Result<Vec<u32>> {
        self.decode_rows(rows, false)?;
        Ok(self.g.next.as_slice::<u32>()[..rows.len()].to_vec())
    }

    /// [`Self::decode_batch`] that also returns each row's logits (`rows.len()` × vocab, row
    /// major), for host-side sampling.
    pub fn decode_batch_logits(&mut self, rows: &[(u32, u32)]) -> Result<Vec<f32>> {
        self.decode_rows(rows, true)?;
        let t = Instant::now();
        let out = self.last_logits(rows.len()).to_vec();
        self.last_host_ms.2 = t.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }

    /// Logits of the first `rows` output rows of the last call that copied logits
    /// (`rows` × vocab, row major).
    pub fn last_logits(&self, rows: usize) -> &[f32] {
        &self.g.logits_host.as_slice::<f32>()[..rows * self.g.model.cfg.vocab as usize]
    }

    fn decode_rows(&mut self, rows: &[(u32, u32)], want_logits: bool) -> Result<()> {
        ensure!(!rows.is_empty() && rows.len() <= self.g.cfg.max_batch as usize, "decode_batch: 1..=max_batch rows");
        let mut seen = vec![false; self.g.cfg.n_seq as usize];
        for &(s, _) in rows {
            ensure!((s as usize) < seen.len() && !std::mem::replace(&mut seen[s as usize], true), "decode_batch: sequence {s} twice or out of range");
        }
        self.last_host_ms = (0.0, 0.0, 0.0);
        let gpu = self.run_chunk(rows, (0..rows.len() as u32).collect(), want_logits)?;
        self.last_gpu_ns = Some(gpu);
        self.swap_step()
    }

    /// Record, submit and wait for one chunk of `rows` = (sequence, token); `out_rows` are
    /// the rows whose logits / argmax are produced (into `logits_host` / `next`, in order).
    fn run_chunk(&mut self, rows: &[(u32, u32)], out_rows: Vec<u32>, want_logits: bool) -> Result<f64> {
        let t0 = Instant::now();
        let lay = self.layout(rows, out_rows)?;
        self.arena.reset()?;
        self.rec.begin()?;
        // M12: streamed expert layers copy on the transfer queue, overlapped with compute.
        let mut stream = match self.copyq.as_mut() {
            Some(q) if self.g.model.plan.cold > 0 => {
                Some(StreamJobs { copy_sem: q.timeline.sem, pbase: q.timeline.value, csem: self.csem.sem, cbase: self.csem.value, jobs: Vec::new() })
            }
            _ => None,
        };
        self.g.record(&mut self.rec, &mut self.arena, &lay, want_logits, stream.as_mut())?;
        if let (Some(st), Some(q)) = (stream, self.copyq.as_mut()) {
            for (j, regions) in st.jobs.iter().enumerate() {
                // Slot j % 2 was last read by job j - 2, in the segment that ended at
                // split j - 1 (compute value cbase + j).
                let wait = (j >= 2).then(|| (st.csem, st.cbase + j as u64));
                q.submit(regions, wait)?;
            }
            self.csem.value = st.cbase + st.jobs.len() as u64;
        }
        let t1 = Instant::now();
        let ns = self.rec.submit_wait()?.unwrap_or(0.0);
        self.observe(rows.len());
        self.last_host_ms.0 += (t1 - t0).as_secs_f64() * 1e3;
        self.last_host_ms.1 += t1.elapsed().as_secs_f64() * 1e3;
        if let Some(cap) = self.g.capture.as_mut() {
            cap.t = rows.len();
        }
        for &(s, _) in rows {
            self.seq_pos[s as usize] += 1;
        }
        self.pos = self.seq_pos[0];
        Ok(ns)
    }

    /// M13: fold the routed expert ids of the last call (`t` rows) into the decayed scores.
    fn observe(&mut self, t: usize) {
        let Some(log) = &self.g.route_ids else { return };
        let k = self.g.model.cfg.n_expert_used as usize;
        let stride = self.g.cfg.max_batch as usize * k;
        let ids = log.as_slice::<u32>();
        for (li, r) in self.res.iter_mut().enumerate() {
            let Some(r) = r else { continue };
            r.score.iter_mut().for_each(|s| *s *= SCORE_DECAY);
            for &e in &ids[li * stride..][..t * k] {
                if let Some(s) = r.score.get_mut(e as usize) {
                    *s += 1.0;
                }
            }
        }
    }

    /// M13: pick up to `budget` cold experts whose scores beat the weakest pool experts of
    /// their layer (by more than SWAP_MARGIN), best gain first, and reserve a spare host
    /// entry for each victim. Maps are unchanged until the copies land.
    fn plan_swaps(&mut self, budget: usize) -> Vec<Swap> {
        if budget == 0 || self.g.emap.is_none() {
            return Vec::new();
        }
        // Candidate pairs (gain, layer, cold expert, pool victim), best per layer first.
        let mut cand: Vec<(f32, usize, u32, u32)> = Vec::new();
        for (li, r) in self.res.iter().enumerate() {
            let Some(r) = r else { continue };
            let mut cold: Vec<u32> = (0..r.map.len() as u32).filter(|&e| r.map[e as usize] & EMAP_COLD != 0).collect();
            cold.sort_by(|&a, &b| r.score[b as usize].total_cmp(&r.score[a as usize]));
            let mut hot = r.pool_owner.clone();
            hot.sort_by(|&a, &b| r.score[a as usize].total_cmp(&r.score[b as usize]));
            for (&e, &v) in cold.iter().zip(&hot).take(r.free.len()) {
                let gain = r.score[e as usize] - r.score[v as usize];
                if gain <= SWAP_MARGIN {
                    break;
                }
                cand.push((gain, li, e, v));
            }
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        cand.truncate(budget);
        cand.into_iter()
            .map(|(_, li, e, v)| {
                let r = self.res[li].as_mut().expect("resident state");
                let spare = r.free.pop().expect("free host entry");
                Swap { li, e, v, p: r.map[v as usize], h: r.map[e as usize] & !EMAP_COLD, spare }
            })
            .collect()
    }

    /// Copy regions of one stage of a swap batch: the victims' pool entries to their spare
    /// host entries (evicting), or the promoted experts' host entries into the freed pool
    /// entries (filling). Returns the regions and their bytes.
    fn swap_regions(&self, swaps: &[Swap], stage: SwapStage) -> (Vec<(BufferRange, BufferRange, u64)>, u64) {
        let m = self.g.model;
        let (mut out, mut bytes) = (Vec::new(), 0u64);
        for s in swaps {
            let l = &m.layers[s.li];
            let cl = l.cold.as_ref().expect("cold layer");
            for (i, w) in l.expert_weights().iter().enumerate() {
                let st = cl.strides[i];
                let pr = w.range();
                let pool_at = BufferRange { offset: pr.offset + s.p as u64 * st, range: st, ..pr };
                out.push(match stage {
                    SwapStage::Evicting => (pool_at, cl.host[i].slice(s.spare as u64 * st, st), st),
                    SwapStage::Filling => (cl.host[i].slice(s.h as u64 * st, st), pool_at, st),
                });
                bytes += st;
            }
        }
        (out, bytes)
    }

    /// Apply a finished stage of a swap batch to the maps (host truth and the GPU copy).
    /// Evicting done: each victim now reads its host copy and its pool entry is unmapped.
    /// Filling done: each promoted expert reads its pool entry and its old host entry is free.
    fn apply_swaps(&mut self, swaps: &[Swap], stage: SwapStage) {
        for s in swaps {
            let r = self.res[s.li].as_mut().expect("resident state");
            match stage {
                SwapStage::Evicting => r.map[s.v as usize] = EMAP_COLD | s.spare,
                SwapStage::Filling => {
                    r.map[s.e as usize] = s.p;
                    r.pool_owner[s.p as usize] = s.e;
                    r.free.insert(0, s.h); // reused after the current spares
                }
            }
        }
        let emap = self.g.emap.as_mut().expect("expert maps");
        for s in swaps {
            let r = self.res[s.li].as_ref().expect("resident state");
            emap.bytes_mut()[s.li * self.g.emap_stride as usize..][..r.map.len() * 4].copy_from_slice(bytemuck::cast_slice(&r.map));
        }
    }

    /// Submit one stage's copies. On the transfer queue they run asynchronously (returns the
    /// timeline value that completes them); without one they run inline on the compute queue
    /// and are waited for (returns 0).
    fn submit_swaps(&mut self, swaps: &[Swap], stage: SwapStage) -> Result<u64> {
        let (regions, bytes) = self.swap_regions(swaps, stage);
        self.res_stats.swap_bytes += bytes;
        match self.copyq.as_mut() {
            Some(q) => q.submit(&regions, None),
            None => {
                self.rec.begin()?;
                for &(s, d, n) in &regions {
                    self.rec.copy(s, d, n);
                }
                self.rec.submit_wait()?;
                Ok(0)
            }
        }
    }

    /// Whether the copy timeline reached `value` (`wait`: block until it does).
    fn copies_done(&self, value: u64, wait: bool) -> Result<bool> {
        let Some(q) = self.copyq.as_ref() else { return Ok(true) };
        if wait {
            q.timeline.wait(value)?;
            return Ok(true);
        }
        Ok(q.timeline.reached()? >= value)
    }

    /// M13 async swaps, called after every forward call (the compute queue is idle then). A
    /// swap batch runs in two stages, each overlapping the following forward calls:
    /// 1. **Evicting:** victims are copied pool → spare host entry. The maps are unchanged,
    ///    so compute keeps reading the victims from the pool (both sides only read it).
    /// 2. **Filling** (once 1 landed): victims are remapped to their host copies, then the
    ///    promoted experts are copied host → the freed pool entries, which no map points to.
    /// 3. Once 2 landed, the promoted experts are remapped to the pool and a new batch starts.
    ///
    /// A stage whose copies are still in flight is left alone, so a call never waits on swaps.
    fn swap_step(&mut self) -> Result<()> {
        if promote_per_call() == 0 || self.g.emap.is_none() {
            return Ok(());
        }
        let budget = self.swap_budget();
        let t0 = Instant::now();
        match self.pending.take() {
            Some(p) if !self.copies_done(p.value, false)? => self.pending = Some(p),
            Some(p) => self.advance(p, true)?,
            None => self.start_swaps(budget)?,
        }
        self.res_stats.swap_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Move a batch whose copies landed to its next stage; after the last one, optionally
    /// start a new batch.
    fn advance(&mut self, p: PendingSwaps, restart: bool) -> Result<()> {
        match p.stage {
            SwapStage::Evicting => {
                self.apply_swaps(&p.swaps, SwapStage::Evicting);
                let value = self.submit_swaps(&p.swaps, SwapStage::Filling)?;
                self.pending = Some(PendingSwaps { swaps: p.swaps, stage: SwapStage::Filling, value });
            }
            SwapStage::Filling => {
                self.apply_swaps(&p.swaps, SwapStage::Filling);
                self.res_stats.swaps += p.swaps.len() as u64;
                self.settling = self.settling.saturating_sub(1);
                if restart {
                    self.start_swaps(self.swap_budget())?;
                }
            }
        }
        Ok(())
    }

    /// Swaps per batch: unlimited (each layer's spares) while settling after a prefill, else
    /// the per-call cap.
    fn swap_budget(&self) -> usize {
        if self.settling > 0 {
            usize::MAX
        } else {
            promote_per_call()
        }
    }

    /// Plan a swap batch and submit its evictions (a settle ends when nothing is left to
    /// swap).
    fn start_swaps(&mut self, budget: usize) -> Result<()> {
        let swaps = self.plan_swaps(budget);
        if swaps.is_empty() {
            self.settling = 0;
        } else {
            let value = self.submit_swaps(&swaps, SwapStage::Evicting)?;
            self.pending = Some(PendingSwaps { swaps, stage: SwapStage::Evicting, value });
        }
        Ok(())
    }

    /// Complete the batch in flight, if any (blocking).
    fn finish_swaps(&mut self) -> Result<()> {
        while let Some(p) = self.pending.take() {
            self.copies_done(p.value, true)?;
            self.advance(p, false)?;
        }
        Ok(())
    }

    /// After a prefill, whose routing is a good predictor of the decode's: rebalance until the
    /// pools stop changing, in at most `rounds` batches of the full per-layer spare budget.
    /// `sync`: run them here, blocking; else asynchronously, advanced by the following calls'
    /// [`Self::swap_step`], so the prefill returns at once (see [`ASYNC_SETTLE_MIN_SEQS`]).
    fn settle(&mut self, rounds: usize, sync: bool) -> Result<()> {
        if promote_per_call() == 0 || self.g.emap.is_none() {
            return Ok(());
        }
        let t0 = Instant::now();
        self.settling = rounds;
        if sync {
            self.finish_swaps()?;
            while self.settling > 0 {
                self.start_swaps(usize::MAX)?;
                if self.pending.is_none() {
                    break;
                }
                self.finish_swaps()?;
            }
            self.settling = 0;
        } else if self.pending.is_none() {
            self.start_swaps(usize::MAX)?;
        }
        self.res_stats.swap_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Positions, KV bases and per-sequence runs for `rows`; writes the input buffers.
    fn layout(&mut self, rows: &[(u32, u32)], out_rows: Vec<u32>) -> Result<Layout> {
        let (ctx_len, n_seq) = (self.g.cfg.ctx_len, self.g.cfg.n_seq);
        ensure!(!rows.is_empty() && rows.len() <= self.g.cfg.max_batch as usize, "chunk of {} rows", rows.len());
        ensure!(out_rows.len() <= n_seq.max(1) as usize, "more output rows than sequences");
        let mut next = self.seq_pos.clone();
        let (mut toks, mut pos, mut base) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for (i, &(s, tok)) in rows.iter().enumerate() {
            ensure!(s < n_seq, "sequence {s} out of range (n_seq {n_seq})");
            let p = &mut next[s as usize];
            ensure!(*p < ctx_len, "sequence {s}: context full ({ctx_len})");
            toks.push(tok);
            pos.push(*p);
            base.push(s * ctx_len);
            *p += 1;
            match runs.last_mut() {
                Some((start, len)) if rows[*start as usize].0 == s => *len += 1,
                _ => runs.push((i as u32, 1)),
            }
        }
        let n = rows.len();
        self.g.tokens.bytes_mut()[..n * 4].copy_from_slice(bytemuck::cast_slice(&toks));
        self.g.positions.bytes_mut()[..n * 4].copy_from_slice(bytemuck::cast_slice(&pos));
        self.g.kv_base.bytes_mut()[..n * 4].copy_from_slice(bytemuck::cast_slice(&base));
        Ok(Layout { t: n as u32, runs, out_rows })
    }

    /// Feed one token to sequence 0 and return the greedy next token (argmax on the GPU).
    /// Uses a command buffer recorded on first use and resubmitted afterwards.
    pub fn decode_greedy(&mut self, token: u32) -> Result<u32> {
        if self.g.capture.is_some() {
            let l = self.forward(&[token])?;
            return Ok(argmax(&l));
        }
        self.decode_one(0, token, false)
    }

    /// Feed one token to sequence `seq` through the reusable decode command buffer (as
    /// [`Self::decode_greedy`]) and return the greedy next token. `want_logits`: also copy
    /// the logits to the host ([`Self::last_logits`]); switching it re-records the buffer.
    pub fn decode_one(&mut self, seq: u32, token: u32, want_logits: bool) -> Result<u32> {
        let t0 = Instant::now();
        let lay = self.layout(&[(seq, token)], vec![0])?;
        if self.dec_ready != Some(want_logits) {
            // Recording depends on t (= 1) only: the sequence comes in through the
            // position / KV-base buffers written by `layout`.
            self.dec_arena.reset()?;
            self.dec_rec.begin_reusable()?;
            self.g.record(&mut self.dec_rec, &mut self.dec_arena, &lay, want_logits, None)?;
            self.dec_rec.end()?;
            self.dec_ready = Some(want_logits);
        }
        let t1 = Instant::now();
        self.last_gpu_ns = self.dec_rec.resubmit_wait()?;
        let t2 = Instant::now();
        self.seq_pos[seq as usize] += 1;
        self.pos = self.seq_pos[0];
        let next = self.g.next.as_slice::<u32>()[0];
        self.last_host_ms = ((t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3, t2.elapsed().as_secs_f64() * 1e3);
        self.observe(1);
        self.swap_step()?;
        Ok(next)
    }

    /// Run one decode step through the per-call recorder with a GPU timestamp after every
    /// dispatch; returns (pipeline + grid, ns) per dispatch and the greedy next token.
    pub fn profile_step(&mut self, token: u32) -> Result<(Vec<(String, f64)>, u32)> {
        self.rec.enable_profiling(8192)?;
        let l = self.forward(&[token])?;
        Ok((self.rec.profile_results()?, argmax(&l)))
    }

    /// Run one batched decode step (as [`Self::decode_batch`]) with a GPU timestamp after
    /// every dispatch; returns (pipeline + grid, ns) per dispatch.
    pub fn profile_batch(&mut self, rows: &[(u32, u32)]) -> Result<Vec<(String, f64)>> {
        self.rec.enable_profiling(8192)?;
        self.decode_batch(rows)?;
        self.rec.profile_results()
    }

    /// Profile one prefill chunk (the first `max_batch` of `tokens`); advances `pos` like
    /// [`Self::forward`] (call [`Self::reset`] afterwards to start over).
    pub fn profile_forward(&mut self, tokens: &[u32]) -> Result<Vec<(String, f64)>> {
        self.rec.enable_profiling(8192)?;
        let n = tokens.len().min(self.g.cfg.max_batch as usize);
        self.forward(&tokens[..n])?;
        self.rec.profile_results()
    }

    /// The GPU argmax of the last call's first `n` output rows.
    pub fn last_tokens(&self, n: usize) -> Vec<u32> {
        self.g.next.as_slice::<u32>()[..n].to_vec()
    }

    /// The GPU argmax of the last forward call's (first output row's) logits.
    pub fn last_argmax(&self) -> u32 {
        self.g.next.as_slice::<u32>()[0]
    }

    pub fn device(&self) -> &'a DeviceContext {
        self.ctx
    }
}

/// Rows of one forward chunk: `t` rows, contiguous runs of one sequence `(start, len)`, and
/// the rows whose logits are produced.
struct Layout {
    t: u32,
    runs: Vec<(u32, u32)>,
    out_rows: Vec<u32>,
}

impl Layout {
    /// Every row its own sequence (batched decode): attention in one split-KV dispatch.
    fn one_row_per_seq(&self) -> bool {
        self.runs.iter().all(|r| r.1 == 1)
    }
}

impl<'a> Graph<'a, '_> {
    /// Record one forward pass over `t` tokens (inputs in `tokens` / `positions`). The
    /// recording does not depend on the positions' values, only on `t`.
    fn record(&self, rec: &mut Recorder, ar: &mut DescriptorArena, lay: &Layout, want_logits: bool, mut stream: Option<&mut StreamJobs>) -> Result<()> {
        let t = lay.t;
        let c = &self.model.cfg;
        let (ops, s, m) = (&self.ops, &self.s, self.model);
        let cap = self.capture.as_ref();
        let mb = self.cfg.max_batch as u64;
        let f = 4u64;
        // Prefill chunks use the quantized GEMM (weights read once per tile of tokens);
        // short chunks and decode use the GEMV path with norms/SwiGLU fused into its input.
        let gemm = t >= gemm_min_tokens(ops.uses_coopmat());
        // The MoE GEMV reads the explicitly normed `h` when the dense path is a GEMM, but a
        // GEMM can't apply a fused norm, so MoE GEMM implies dense GEMM.
        // Int8 MoE GEMV available (tensor-core sessions only: it is not bit-exact).
        let dot_ok = ops.uses_coopmat() && ops.has_gemv_dot() && moe_dot_enabled();
        let moe_gemm = gemm && t >= moe_gemm_min_tokens(dot_ok);
        // MoE over several tokens below the GEMM threshold: int8 grouped GEMV.
        let moe_dot = dot_ok && !moe_gemm && t >= moe_dot_min_tokens();
        // Quantized MoE input (`quant_q8`) for `rows` rows of `k`, read by gemv_dot.
        let q8 = |rows: u32, k: u32| (s.xq.slice(0, q8_bytes(rows, k)), s.xd.slice(0, q8_scale_bytes(rows, k)));
        let quant = |rec: &mut Recorder, ar: &mut DescriptorArena, src: BufferRange, xin: XIn, rows: u32, k: u32| -> Result<()> {
            let (qs, ds) = q8(rows, k);
            ops.quant_q8(rec, ar, src, xin, qs, ds, rows, k)?;
            rec.barrier();
            Ok(())
        };
        let act = |b: &DeviceBuffer, width: u32| b.slice(0, t as u64 * width as u64 * f);
        let x = act(&s.x, c.dim);
        let h = act(&s.h, c.dim);
        let qb = act(&s.q, c.q_dim());
        let kb = act(&s.k, c.kv_dim());
        let vb = act(&s.v, c.kv_dim());
        let attn = act(&s.attn, c.q_dim());
        let pos = self.positions.slice(0, t as u64 * 4);
        let kvb = self.kv_base.slice(0, t as u64 * 4);
        let tok = self.tokens.slice(0, t as u64 * 4);

        // Input of the projections after a norm: GEMV reads the residual and normalizes on
        // the fly; GEMM reads `h` from an explicit rms_norm.
        let norm_in = |rec: &mut Recorder, ar: &mut DescriptorArena, w: &Weight| -> Result<(BufferRange, XIn)> {
            if gemm {
                ops.rms_norm(rec, ar, x, w.range(), h, t, c.dim, c.eps)?;
                rec.barrier();
                Ok((h, XIn::Plain))
            } else {
                Ok((x, XIn::RmsNorm { weight: w.range(), eps: c.eps }))
            }
        };
        // dst (+)= W · xin(src) over the t tokens (dense weights).
        let lin = |rec: &mut Recorder, ar: &mut DescriptorArena, w: W, src: BufferRange, xin: XIn, dst: BufferRange, acc: bool| {
            if gemm {
                ops.gemm_q(rec, ar, w.q, w.range(), src, dst, None, t, w.n, w.k, 1, acc)
            } else {
                ops.gemv_ex(rec, ar, w.q, w.range(), src, xin, dst, None, w.n, w.k, t, 1, acc)
            }
        };
        // Expert weights over `cols` slots: GEMV with per-column expert ids, or grouped GEMM
        // over the tiles of the slots listed per expert. With an expert map (M13), only the
        // experts of that residency pass.
        let moe_lin = |rec: &mut Recorder,
                       ar: &mut DescriptorArena,
                       w: W,
                       src: BufferRange,
                       xin: XIn,
                       dst: BufferRange,
                       ids: BufferRange,
                       grp: BufferRange,
                       cols: u32,
                       x_div: u32,
                       emap: Option<EMap>| {
            if moe_gemm {
                ops.gemm_q_mapped(rec, ar, w.q, w.range(), src, dst, Some((grp, c.n_expert)), emap, cols, w.n, w.k, x_div, false)
            } else if moe_dot && w.q != QType::F32 {
                // x was quantized by `quant` (ffn_in / before the down projection).
                ops.gemv_dot_grouped(rec, ar, w.q, w.range(), q8(cols / x_div, w.k), dst, (grp, c.n_expert), emap, w.n, w.k, cols, x_div, false)
            } else {
                ops.gemv_mapped(rec, ar, w.q, w.range(), src, xin, dst, Some(ids), emap, w.n, w.k, cols, x_div, false)
            }
        };

        ops.get_rows(rec, ar, m.token_embd.q, m.token_embd.range(), tok, x, c.dim, t)?;
        rec.barrier();

        // FFN gate/up over one or two residency passes (same gate/up layout in each).
        // Returns the down projection's input and transform: the fused gate|up output with
        // SwiGLU applied inside the down GEMV, or SwiGLU activations computed here (GEMM
        // path, or separate gate/up weights).
        let ffn_in = |rec: &mut Recorder,
                      ar: &mut DescriptorArena,
                      passes: &[Pass],
                      src: BufferRange,
                      xin: XIn,
                      cols: u32,
                      ffn_w: u32,
                      moe: Option<(BufferRange, BufferRange)>,
                      x_div: u32|
         -> Result<(BufferRange, XIn)> {
            let width = cols as u64 * ffn_w as u64 * f;
            let a = s.up.slice(0, width);
            // Whether these projections run as a GEMM (no fused SwiGLU on the down input).
            let gemm = if moe.is_some() { moe_gemm } else { gemm };
            let proj = |rec: &mut Recorder, ar: &mut DescriptorArena, w: W, dst: BufferRange, em: Option<EMap>| match moe {
                Some((ids, grp)) => moe_lin(rec, ar, w, src, xin, dst, ids, grp, cols, x_div, em),
                None => lin(rec, ar, w, src, xin, dst, false),
            };
            let out = match passes[0].gu {
                GU::Fused(_) => {
                    let y = s.gate.slice(0, 2 * width);
                    for p in passes {
                        let GU::Fused(w) = p.gu else { anyhow::bail!("mixed gate/up layouts") };
                        proj(rec, ar, w, y, p.emap)?;
                    }
                    if gemm {
                        rec.barrier();
                        ops.swiglu_fused(rec, ar, y, a, ffn_w, cols)?;
                        (a, XIn::Plain)
                    } else {
                        (y, XIn::SwiGlu)
                    }
                }
                GU::Separate(..) => {
                    let g = s.gate.slice(0, width);
                    for p in passes {
                        let GU::Separate(gate, up) = p.gu else { anyhow::bail!("mixed gate/up layouts") };
                        proj(rec, ar, gate, g, p.emap)?;
                        proj(rec, ar, up, a, p.emap)?;
                    }
                    rec.barrier();
                    ops.swiglu(rec, ar, g, a, a, cols * ffn_w)?;
                    (a, XIn::Plain)
                }
            };
            rec.barrier();
            Ok(out)
        };

        // Cold-expert slot copies recorded inline (no transfer queue), for slot alternation.
        let mut inline_jobs = 0usize;
        for (li, l) in m.layers.iter().enumerate() {
            // --- attention ---
            let (src, xin) = norm_in(rec, ar, &l.attn_norm)?;
            lin(rec, ar, W::of(&l.q), src, xin, qb, false)?;
            lin(rec, ar, W::of(&l.k), src, xin, kb, false)?;
            lin(rec, ar, W::of(&l.v), src, xin, vb, false)?;
            rec.barrier();
            let (kc, vc) = (self.k_cache[li].whole(), self.v_cache[li].whole());
            if c.head_dim <= 128 {
                let (qn, kn) = (l.q_norm.range(), l.k_norm.range());
                ops.qk_norm_rope(rec, ar, qb, kb, vb, qn, kn, self.rope.whole(), pos, kc, vc, kvb, t, c.n_head, c.n_kv_head, c.head_dim, c.eps)?;
            } else {
                ops.rms_norm(rec, ar, qb, l.q_norm.range(), qb, t * c.n_head, c.head_dim, c.eps)?;
                ops.rms_norm(rec, ar, kb, l.k_norm.range(), kb, t * c.n_kv_head, c.head_dim, c.eps)?;
                rec.barrier();
                ops.rope(rec, ar, qb, pos, self.rope.whole(), t, c.n_head, c.head_dim)?;
                ops.rope(rec, ar, kb, pos, self.rope.whole(), t, c.n_kv_head, c.head_dim)?;
                rec.barrier();
                ops.kv_store(rec, ar, kb, vb, kc, vc, pos, kvb, t, c.kv_dim())?;
            }
            rec.barrier();
            if lay.one_row_per_seq() {
                // Batched decode (or one token): one split-KV dispatch over every row's own
                // sequence region of the cache.
                ops.attention(rec, ar, qb, kc, vc, attn, s.scores.whole(), t, c.n_head, c.n_kv_head, c.head_dim, self.cfg.ctx_len, pos, kvb, false)?;
            } else {
                // One dispatch per sequence run (the query-block kernel shares K/V tiles
                // across the run's rows). Row slices must be offset-aligned (prefill_multi).
                for &(r0, n) in &lay.runs {
                    let rows = |b: &DeviceBuffer, w: u32| b.slice(r0 as u64 * w as u64 * f, n as u64 * w as u64 * f);
                    let (p, kb0) = (self.positions.slice(r0 as u64 * 4, n as u64 * 4), self.kv_base.slice(r0 as u64 * 4, n as u64 * 4));
                    ops.attention(rec, ar, rows(&s.q, c.q_dim()), kc, vc, rows(&s.attn, c.q_dim()), s.scores.whole(), n, c.n_head, c.n_kv_head, c.head_dim, self.cfg.ctx_len, p, kb0, true)?;
                }
            }
            rec.barrier();
            // Output projection with the residual add fused: x += Wo · attn.
            lin(rec, ar, W::of(&l.o), attn, XIn::Plain, x, true)?;
            rec.barrier();

            // --- feed-forward ---
            let (src, xin) = norm_in(rec, ar, &l.ffn_norm)?;
            match &l.ffn {
                Ffn::Dense { gate_up, down } => {
                    let p = [Pass { gu: GU::of(gate_up), down: W::of(down), emap: None }];
                    let (dx, dxin) = ffn_in(rec, ar, &p, src, xin, t, c.ffn, None, 1)?;
                    lin(rec, ar, W::of(down), dx, dxin, x, true)?;
                }
                Ffn::Moe { router, gate_up, down } => {
                    let k = c.n_expert_used;
                    // M13: a partially resident layer runs each expert projection twice: the
                    // hot pass over its VRAM pool, the cold pass over its host entries, read in
                    // place from pinned memory (short chunks touch few cold experts: only those
                    // cross PCIe) or copied into a VRAM slot first (long chunks touch most of
                    // them). The copy completes at the barrier after the router.
                    let mut copies: Vec<(BufferRange, BufferRange, u64)> = Vec::new();
                    let mut passes = vec![Pass { gu: GU::of(gate_up), down: W::of(down), emap: None }];
                    if let (Some(cl), Some(emap)) = (&l.cold, &self.emap) {
                        let map = emap.slice(li as u64 * self.emap_stride, c.n_expert as u64 * 4);
                        passes[0].emap = Some(EMap { map, pass: EPass::Hot });
                        let lens: Vec<u64> = cl.strides.iter().map(|s| s * cl.entries as u64).collect();
                        let pool = l.expert_weights();
                        let ws: Vec<W> = if t >= copy_min_tokens() {
                            let job = stream.as_deref().map_or(inline_jobs, |st| st.jobs.len());
                            inline_jobs += 1;
                            let slot = &m.slots[job % m.slots.len()];
                            let (offs, _) = slot_offsets(&lens, m.slot_align);
                            (0..pool.len())
                                .map(|i| {
                                    let dst = slot.slice(offs[i], lens[i]);
                                    copies.push((cl.host[i].whole(), dst, lens[i]));
                                    W { q: pool[i].q, r: dst, n: pool[i].n, k: pool[i].k }
                                })
                                .collect()
                        } else {
                            (0..pool.len()).map(|i| W { q: pool[i].q, r: cl.host[i].slice(0, lens[i]), n: pool[i].n, k: pool[i].k }).collect()
                        };
                        let gu = match gate_up {
                            GateUp::Fused(_) => GU::Fused(ws[0]),
                            GateUp::Separate { .. } => GU::Separate(ws[0], ws[1]),
                        };
                        passes.push(Pass { gu, down: ws[ws.len() - 1], emap: Some(EMap { map, pass: EPass::Cold }) });
                    }
                    // The FFN runs over sub-chunks of at most MOE_CHUNK rows, so the MoE scratch
                    // (slots × expert FFN, slots × dim) is sized for that, not for the whole
                    // chunk; a layer's cold experts are still copied once per chunk.
                    let row = |b: BufferRange, r0: u32, n: u32| BufferRange { offset: b.offset + r0 as u64 * c.dim as u64 * f, range: n as u64 * c.dim as u64 * f, ..b };
                    let mut copies = Some(copies);
                    let mut r0 = 0;
                    while r0 < t {
                        let n = moe_chunk().min(t - r0);
                        let slots = n * k;
                        let (src, xs) = (row(src, r0, n), row(x, r0, n));
                        let logits = s.router_logits.slice(0, n as u64 * c.n_expert as u64 * f);
                        let ids = s.expert_ids.slice(0, slots as u64 * 4);
                        let wts = s.expert_w.slice(0, slots as u64 * 4);
                        let grp = s.groups.slice(0, moe_group_words(slots, c.n_expert) * 4);
                        // Router: 128 rows is too few GEMM tiles to fill the GPU, and its
                        // weights (1 MB) stay in L2, so it is a batched GEMV on both paths.
                        let r = router;
                        ops.gemv_ex(rec, ar, r.q, r.range(), src, xin, logits, None, r.n, r.k, n, 1, false)?;
                        rec.barrier();
                        ops.moe_route(rec, ar, logits, ids, wts, n, c.n_expert, k, true)?;
                        rec.barrier();
                        if moe_gemm {
                            ops.moe_group(rec, ar, ids, grp, slots, c.n_expert)?;
                            rec.barrier();
                        } else if moe_dot {
                            ops.moe_group_dot(rec, ar, ids, grp, slots, c.n_expert)?;
                            rec.barrier();
                        }
                        let id_at = (li as u64 * mb + r0 as u64) * k as u64 * 4;
                        if let Some(cap) = cap {
                            let len = slots as u64 * 4;
                            rec.copy(ids, cap.ids.slice(id_at, len), len);
                        }
                        if let (Some(log), true) = (&self.route_ids, l.cold.is_some()) {
                            let len = slots as u64 * 4;
                            rec.copy(ids, log.slice(id_at, len), len);
                        }
                        match copies.take().filter(|c| !c.is_empty()) {
                            // M12: the copy runs on the transfer queue (submitted after
                            // recording); the compute stream splits here and the rest waits
                            // for it. Job i signals the copy timeline with pbase + i + 1.
                            Some(cp) => match stream.as_deref_mut() {
                                Some(st) => {
                                    let i = st.jobs.len() as u64;
                                    rec.split((st.csem, st.cbase + i + 1), (st.copy_sem, st.pbase + i + 1))?;
                                    st.jobs.push(cp);
                                }
                                None => {
                                    for (src, dst, len) in cp {
                                        rec.copy(src, dst, len);
                                    }
                                    rec.barrier();
                                }
                            },
                            None => {}
                        }
                        if moe_dot {
                            quant(rec, ar, src, xin, n, c.dim)?;
                        }
                        let (dx, dxin) = ffn_in(rec, ar, &passes, src, xin, slots, c.expert_ffn, Some((ids, grp)), k)?;
                        if moe_dot {
                            quant(rec, ar, dx, dxin, slots, c.expert_ffn)?;
                        }
                        let y = s.expert_out.slice(0, slots as u64 * c.dim as u64 * f);
                        for p in &passes {
                            moe_lin(rec, ar, p.down, dx, dxin, y, ids, grp, slots, 1, p.emap)?;
                        }
                        rec.barrier();
                        ops.moe_combine(rec, ar, xs, y, wts, n, c.dim, k)?;
                        r0 += n;
                        if r0 < t {
                            rec.barrier(); // the next sub-chunk reuses the MoE scratch
                        }
                    }
                }
            }
            rec.barrier();
            if let Some(cap) = cap {
                let len = t as u64 * c.dim as u64 * f;
                rec.copy(x, cap.hidden.slice(li as u64 * mb * c.dim as u64 * f, len), len);
            }
            // Prefill: one submission per layer, so a slow GPU stays under the OS GPU timeout
            // (the 680M runs a 2048-token Qwen3-8B chunk in ~20 s, one layer in ~0.6 s).
            if t > self.flush_min_rows && li + 1 < m.layers.len() {
                rec.flush()?;
            }
        }

        // LM head (output_norm fused) for the output rows, then GPU argmax per row.
        let rows_out = lay.out_rows.len() as u32;
        let o = &m.output;
        let logits = s.logits.slice(0, rows_out as u64 * c.vocab as u64 * f);
        let on = XIn::RmsNorm { weight: m.output_norm.range(), eps: c.eps };
        let row_len = c.dim as u64 * f;
        if rows_out == 1 {
            let last = s.x.slice(lay.out_rows[0] as u64 * row_len, row_len);
            ops.gemv_ex(rec, ar, o.q, o.range(), last, on, logits, None, o.n, o.k, 1, 1, false)?;
        } else {
            // Gather the output rows into h, then one LM head over them (GEMM when many).
            for (i, &r) in lay.out_rows.iter().enumerate() {
                rec.copy(s.x.slice(r as u64 * row_len, row_len), s.h.slice(i as u64 * row_len, row_len), row_len);
            }
            rec.barrier();
            let hr = s.h.slice(0, rows_out as u64 * row_len);
            if rows_out >= gemm_min_tokens(ops.uses_coopmat()) {
                ops.rms_norm(rec, ar, hr, m.output_norm.range(), hr, rows_out, c.dim, c.eps)?;
                rec.barrier();
                ops.gemm_q(rec, ar, o.q, o.range(), hr, logits, None, rows_out, o.n, o.k, 1, false)?;
            } else {
                ops.gemv_ex(rec, ar, o.q, o.range(), hr, on, logits, None, o.n, o.k, rows_out, 1, false)?;
            }
        }
        rec.barrier();
        ops.argmax(rec, ar, logits, self.next.slice(0, rows_out as u64 * 4), c.vocab, rows_out)?;
        if want_logits {
            let len = rows_out as u64 * c.vocab as u64 * f;
            rec.copy(logits, self.logits_host.slice(0, len), len);
        }
        Ok(())
    }
}

/// Index of the largest logit (greedy sampling; ties → lowest id).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// A weight as a kernel binds it: type, buffer range and shape. Usually the weight's own
/// buffer; for a streamed expert layer in copy mode, its region of a VRAM slot.
#[derive(Clone, Copy)]
struct W {
    q: QType,
    r: BufferRange,
    n: u32,
    k: u32,
}

impl W {
    fn of(w: &Weight) -> Self {
        Self { q: w.q, r: w.range(), n: w.n, k: w.k }
    }
    fn range(&self) -> BufferRange {
        self.r
    }
}

/// One residency pass of an FFN: its gate/up and down weights and (M13) the expert map
/// pass selecting which experts it computes.
#[derive(Clone, Copy)]
struct Pass {
    gu: GU,
    down: W,
    emap: Option<EMap>,
}

/// FFN gate/up as bound for one forward pass.
#[derive(Clone, Copy)]
enum GU {
    Fused(W),
    Separate(W, W),
}

impl GU {
    fn of(g: &GateUp) -> Self {
        match g {
            GateUp::Fused(w) => GU::Fused(W::of(w)),
            GateUp::Separate { gate, up } => GU::Separate(W::of(gate), W::of(up)),
        }
    }
}

/// M12 bookkeeping for one forward chunk: the copy jobs recorded at each split, and the
/// timeline bases they and the compute segments count from.
struct StreamJobs {
    copy_sem: ash::vk::Semaphore,
    pbase: u64,
    csem: ash::vk::Semaphore,
    cbase: u64,
    jobs: Vec<Vec<(BufferRange, BufferRange, u64)>>,
}
