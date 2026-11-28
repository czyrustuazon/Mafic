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

use vulkan_llm_kernels::ops::{moe_group_words, rope_table, GemvConfigs, Ops, XIn};
use vulkan_llm_kernels::profile::KernelProfiles;
use vulkan_llm_runtime::{
    AsRange, BufferRange, CopyQueue, DescriptorArena, DeviceBuffer, DeviceContext, HostBuffer, MemClass, Recorder, Timeline,
    Submitter,
};

use crate::model::{slot_offsets, Ffn, GateUp, Model, Weight};
use vulkan_llm_kernels::quant::QType;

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
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self { ctx_len: 4096, n_seq: 1, max_batch: 512, coopmat: true }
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
    dec_ready: bool,
    /// M12: transfer-queue copies of streamed expert layers (None without a dedicated
    /// transfer family: copies then run inline on the compute queue) and the compute
    /// stream's timeline, signalled at each split.
    copyq: Option<CopyQueue<'a>>,
    csem: Timeline<'a>,
    /// Next position to fill.
    /// Next position to fill in sequence 0 (single-sequence API).
    pub pos: u32,
    seq_pos: Vec<u32>,
    /// GPU time of the last forward call, ns.
    pub last_gpu_ns: Option<f64>,
    /// Host-side breakdown of the last forward call, ms: (record, submit+wait, readback).
    pub last_host_ms: (f64, f64, f64),
}

/// Chunks of at least this many tokens take the GEMM (prefill) path. Below it the batched
/// GEMV is faster (30B decode, full VRAM: B=8 342 vs 205 tok/s, B=16 373 vs 348; GEMM wins
/// from ~B=24: B=32 582 vs 391), because 8–16 rows waste most of a 64-row GEMM tile.
const GEMM_MIN_TOKENS: u32 = 24;

/// GEMM threshold, overridable with VULKAN_LLM_GEMM_MIN for experiments.
fn gemm_min_tokens() -> u32 {
    std::env::var("VULKAN_LLM_GEMM_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(GEMM_MIN_TOKENS)
}

fn f32_buf<'a>(ctx: &'a DeviceContext, floats: u64) -> Result<DeviceBuffer<'a>> {
    DeviceBuffer::new_class(ctx, floats.max(4) * 4, MemClass::Activations)
}

impl<'a, 'm> Session<'a, 'm> {
    /// Device-local bytes [`Session::new`] will allocate for `c` under `cfg` (KV cache,
    /// RoPE table, scratch), so [`Model::load`] can keep them free in the VRAM budget.
    /// Includes a 64 MiB margin for driver alignment.
    pub fn vram_estimate(c: &crate::ModelConfig, cfg: &SessionConfig) -> u64 {
        let t = cfg.max_batch as u64;
        let slots = t * c.n_expert_used.max(1) as u64;
        let ffn_cols = (t * c.ffn as u64).max(slots * c.expert_ffn as u64);
        let kv = 2 * c.n_layer as u64 * cfg.n_seq as u64 * cfg.ctx_len as u64 * c.kv_dim() as u64 * 4;
        let rope = cfg.ctx_len as u64 * c.head_dim as u64 / 2 * 8;
        let floats = t * c.dim as u64 * 2
            + t * c.q_dim() as u64 * 2
            + t * c.kv_dim() as u64 * 2
            + Ops::attention_scratch_floats(t as u32, c.n_head, c.head_dim, cfg.ctx_len)
            + 3 * ffn_cols
            + t * c.n_expert.max(1) as u64
            + slots * c.dim as u64
            + 2 * slots
            + moe_group_words(slots as u32, c.n_expert.max(1))
            + c.vocab as u64 * cfg.n_seq as u64;
        kv + rope + floats * 4 + (64 << 20)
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
        let kv_bytes = cfg.n_seq as u64 * cfg.ctx_len as u64 * c.kv_dim() as u64 * 4;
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
        let slots = t * c.n_expert_used.max(1) as u64;
        let ffn_cols = (t * c.ffn as u64).max(slots * c.expert_ffn as u64);
        let s = Scratch {
            x: f32_buf(ctx, t * c.dim as u64)?,
            q: f32_buf(ctx, t * c.q_dim() as u64)?,
            k: f32_buf(ctx, t * c.kv_dim() as u64)?,
            v: f32_buf(ctx, t * c.kv_dim() as u64)?,
            attn: f32_buf(ctx, t * c.q_dim() as u64)?,
            scores: f32_buf(ctx, Ops::attention_scratch_floats(t as u32, c.n_head, c.head_dim, cfg.ctx_len))?,
            gate: f32_buf(ctx, 2 * ffn_cols)?, // fused gate|up output
            up: f32_buf(ctx, ffn_cols)?,
            router_logits: f32_buf(ctx, t * c.n_expert.max(1) as u64)?,
            expert_out: f32_buf(ctx, slots * c.dim as u64)?,
            expert_ids: f32_buf(ctx, slots)?,
            expert_w: f32_buf(ctx, slots)?,
            groups: f32_buf(ctx, moe_group_words(slots as u32, c.n_expert.max(1)))?,
            h: f32_buf(ctx, t * c.dim as u64)?,
            logits: f32_buf(ctx, c.vocab as u64 * cfg.n_seq as u64)?,
        };
        let g = Graph {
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
            cfg,
        };
        Ok(Self {
            ctx,
            g,
            rec: Recorder::new(ctx)?,
            arena: DescriptorArena::new(ctx),
            dec_rec: Recorder::new(ctx)?,
            dec_arena: DescriptorArena::new(ctx),
            dec_ready: false,
            copyq: CopyQueue::new(ctx)?,
            csem: Timeline::new(ctx)?,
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
        Ok(next)
    }

    /// One decode step for several sequences at once: `rows` = (sequence, token), each
    /// sequence at most once. Returns the greedy next token per row.
    pub fn decode_batch(&mut self, rows: &[(u32, u32)]) -> Result<Vec<u32>> {
        ensure!(!rows.is_empty() && rows.len() <= self.g.cfg.max_batch as usize, "decode_batch: 1..=max_batch rows");
        let mut seen = vec![false; self.g.cfg.n_seq as usize];
        for &(s, _) in rows {
            ensure!((s as usize) < seen.len() && !std::mem::replace(&mut seen[s as usize], true), "decode_batch: sequence {s} twice or out of range");
        }
        let gpu = self.run_chunk(rows, (0..rows.len() as u32).collect(), false)?;
        self.last_gpu_ns = Some(gpu);
        Ok(self.g.next.as_slice::<u32>()[..rows.len()].to_vec())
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
            Some(q) if !self.g.model.plan.streamed.is_empty() => {
                q.begin()?;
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
        let t0 = Instant::now();
        let lay = self.layout(&[(0, token)], vec![0])?;
        if !self.dec_ready {
            self.dec_arena.reset()?;
            self.dec_rec.begin_reusable()?;
            self.g.record(&mut self.dec_rec, &mut self.dec_arena, &lay, false, None)?;
            self.dec_rec.end()?;
            self.dec_ready = true;
        }
        let t1 = Instant::now();
        self.last_gpu_ns = self.dec_rec.resubmit_wait()?;
        let t2 = Instant::now();
        self.seq_pos[0] += 1;
        self.pos = self.seq_pos[0];
        let next = self.g.next.as_slice::<u32>()[0];
        self.last_host_ms = ((t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3, t2.elapsed().as_secs_f64() * 1e3);
        Ok(next)
    }

    /// Run one decode step through the per-call recorder with a GPU timestamp after every
    /// dispatch; returns (pipeline + grid, ns) per dispatch and the greedy next token.
    pub fn profile_step(&mut self, token: u32) -> Result<(Vec<(String, f64)>, u32)> {
        self.rec.enable_profiling(8192)?;
        let l = self.forward(&[token])?;
        Ok((self.rec.profile_results()?, argmax(&l)))
    }

    /// Profile one prefill chunk (the first `max_batch` of `tokens`); advances `pos` like
    /// [`Self::forward`] (call [`Self::reset`] afterwards to start over).
    pub fn profile_forward(&mut self, tokens: &[u32]) -> Result<Vec<(String, f64)>> {
        self.rec.enable_profiling(8192)?;
        let n = tokens.len().min(self.g.cfg.max_batch as usize);
        self.forward(&tokens[..n])?;
        self.rec.profile_results()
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
        let gemm = t >= gemm_min_tokens();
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
        // over the tiles of the slots listed per expert.
        let moe_lin = |rec: &mut Recorder,
                       ar: &mut DescriptorArena,
                       w: W,
                       src: BufferRange,
                       xin: XIn,
                       dst: BufferRange,
                       ids: BufferRange,
                       grp: BufferRange,
                       cols: u32,
                       x_div: u32| {
            if gemm {
                ops.gemm_q(rec, ar, w.q, w.range(), src, dst, Some((grp, c.n_expert)), cols, w.n, w.k, x_div, false)
            } else {
                ops.gemv_ex(rec, ar, w.q, w.range(), src, xin, dst, Some(ids), w.n, w.k, cols, x_div, false)
            }
        };

        ops.get_rows(rec, ar, m.token_embd.q, m.token_embd.range(), tok, x, c.dim, t)?;
        rec.barrier();

        // FFN gate/up. Returns the down projection's input and transform: the fused gate|up
        // output with SwiGLU applied inside the down GEMV, or SwiGLU activations computed
        // here (GEMM path, or separate gate/up weights).
        let ffn_in = |rec: &mut Recorder,
                      ar: &mut DescriptorArena,
                      gu: GU,
                      src: BufferRange,
                      xin: XIn,
                      cols: u32,
                      ffn_w: u32,
                      moe: Option<(BufferRange, BufferRange)>,
                      x_div: u32|
         -> Result<(BufferRange, XIn)> {
            let width = cols as u64 * ffn_w as u64 * f;
            let a = s.up.slice(0, width);
            let proj = |rec: &mut Recorder, ar: &mut DescriptorArena, w: W, dst: BufferRange| match moe {
                Some((ids, grp)) => moe_lin(rec, ar, w, src, xin, dst, ids, grp, cols, x_div),
                None => lin(rec, ar, w, src, xin, dst, false),
            };
            let out = match gu {
                GU::Fused(w) => {
                    let y = s.gate.slice(0, 2 * width);
                    proj(rec, ar, w, y)?;
                    if gemm {
                        rec.barrier();
                        ops.swiglu_fused(rec, ar, y, a, ffn_w, cols)?;
                        (a, XIn::Plain)
                    } else {
                        (y, XIn::SwiGlu)
                    }
                }
                GU::Separate(gate, up) => {
                    let g = s.gate.slice(0, width);
                    proj(rec, ar, gate, g)?;
                    proj(rec, ar, up, a)?;
                    rec.barrier();
                    ops.swiglu(rec, ar, g, a, a, cols * ffn_w)?;
                    (a, XIn::Plain)
                }
            };
            rec.barrier();
            Ok(out)
        };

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
                    let (dx, dxin) = ffn_in(rec, ar, GU::of(gate_up), src, xin, t, c.ffn, None, 1)?;
                    lin(rec, ar, W::of(down), dx, dxin, x, true)?;
                }
                Ffn::Moe { router, gate_up, down } => {
                    let k = c.n_expert_used;
                    let slots = t * k;
                    let logits = s.router_logits.slice(0, t as u64 * c.n_expert as u64 * f);
                    let ids = s.expert_ids.slice(0, slots as u64 * 4);
                    let wts = s.expert_w.slice(0, slots as u64 * 4);
                    let grp = s.groups.slice(0, moe_group_words(slots, c.n_expert) * 4);
                    // M11: a streamed expert layer is either read in place from pinned host
                    // memory (few tokens touch few experts: only those cross PCIe) or copied
                    // into a VRAM slot first (prefill / batches touch most experts). The copy
                    // completes at the barrier after the router.
                    let mut copies: Vec<(BufferRange, BufferRange, u64)> = Vec::new();
                    let (gu, dn) = if l.streamed() && slots as u64 * 2 >= c.n_expert as u64 {
                        let si = m.plan.streamed.iter().position(|&s| s as usize == li).expect("streamed layer in plan");
                        let slot = &m.slots[si % m.slots.len()];
                        let ws = l.expert_weights();
                        let (offs, _) = slot_offsets(&ws.iter().map(|w| w.bytes).collect::<Vec<_>>(), m.slot_align);
                        let hs: Vec<W> = ws
                            .iter()
                            .zip(&offs)
                            .map(|(w, &o)| {
                                let dst = slot.slice(o, w.bytes);
                                copies.push((w.range(), dst, w.bytes));
                                W { q: w.q, r: dst, n: w.n, k: w.k }
                            })
                            .collect();
                        let gu = match gate_up {
                            GateUp::Fused(_) => GU::Fused(hs[0]),
                            GateUp::Separate { .. } => GU::Separate(hs[0], hs[1]),
                        };
                        (gu, hs[hs.len() - 1])
                    } else {
                        (GU::of(gate_up), W::of(down))
                    };
                    // Router: 128 rows is too few GEMM tiles to fill the GPU, and its weights
                    // (1 MB) stay in L2, so it is a batched GEMV on both paths.
                    let r = router;
                    ops.gemv_ex(rec, ar, r.q, r.range(), src, xin, logits, None, r.n, r.k, t, 1, false)?;
                    rec.barrier();
                    ops.moe_route(rec, ar, logits, ids, wts, t, c.n_expert, k, true)?;
                    rec.barrier();
                    if gemm {
                        ops.moe_group(rec, ar, ids, grp, slots, c.n_expert)?;
                        rec.barrier();
                    }
                    if let Some(cap) = cap {
                        let len = slots as u64 * 4;
                        rec.copy(ids, cap.ids.slice(li as u64 * mb * k as u64 * 4, len), len);
                    }
                    if !copies.is_empty() {
                        match stream.as_deref_mut() {
                            // M12: the copy runs on the transfer queue (submitted after
                            // recording); the compute stream splits here and the rest waits
                            // for it. Job i signals the copy timeline with pbase + i + 1.
                            Some(st) => {
                                let i = st.jobs.len() as u64;
                                rec.split((st.csem, st.cbase + i + 1), (st.copy_sem, st.pbase + i + 1))?;
                                st.jobs.push(copies);
                            }
                            None => {
                                for (src, dst, len) in copies {
                                    rec.copy(src, dst, len);
                                }
                                rec.barrier();
                            }
                        }
                    }
                    let (dx, dxin) = ffn_in(rec, ar, gu, src, xin, slots, c.expert_ffn, Some((ids, grp)), k)?;
                    let y = s.expert_out.slice(0, slots as u64 * c.dim as u64 * f);
                    moe_lin(rec, ar, dn, dx, dxin, y, ids, grp, slots, 1)?;
                    rec.barrier();
                    ops.moe_combine(rec, ar, x, y, wts, t, c.dim, k)?;
                }
            }
            rec.barrier();
            if let Some(cap) = cap {
                let len = t as u64 * c.dim as u64 * f;
                rec.copy(x, cap.hidden.slice(li as u64 * mb * c.dim as u64 * f, len), len);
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
            if rows_out >= gemm_min_tokens() {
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
