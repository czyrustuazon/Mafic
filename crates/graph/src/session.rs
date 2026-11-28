//! M7 graph executor: a static layer loop recorded into **one command buffer per forward
//! call** (a prefill chunk or one decode token). Pipelines are built once ([`Ops`]);
//! descriptor sets are recycled per call; the KV cache lives on the device.
//!
//! Buffer layouts (f32): activations `[T][dim]`; KV cache per layer `[ctx][kv_heads][head_dim]`
//! so a token's K/V is one contiguous copy at `pos * kv_dim`.

use anyhow::{ensure, Result};

use vulkan_llm_kernels::ops::{rope_table, GemvConfigs, Ops};
use vulkan_llm_kernels::profile::KernelProfiles;
use vulkan_llm_runtime::{
    AsRange, BufferRange, DescriptorArena, DeviceBuffer, DeviceContext, HostBuffer, Recorder,
    Submitter,
};

use crate::model::{Ffn, Model, Weight};

pub struct SessionConfig {
    /// KV cache length (max positions).
    pub ctx_len: u32,
    /// Max tokens per forward call; longer prompts are fed in chunks.
    pub max_batch: u32,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self { ctx_len: 4096, max_batch: 256 }
    }
}

struct Scratch<'a> {
    x: DeviceBuffer<'a>,
    h: DeviceBuffer<'a>,
    h2: DeviceBuffer<'a>,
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
}

struct Capture<'a> {
    hidden: HostBuffer<'a>,
    ids: HostBuffer<'a>,
    /// Tokens in the last captured chunk.
    t: usize,
}

pub struct Session<'a, 'm> {
    ctx: &'a DeviceContext,
    model: &'m Model<'a>,
    ops: Ops<'a>,
    cfg: SessionConfig,
    k_cache: Vec<DeviceBuffer<'a>>,
    v_cache: Vec<DeviceBuffer<'a>>,
    rope: DeviceBuffer<'a>,
    s: Scratch<'a>,
    /// Host-visible inputs/outputs (written/read directly by the CPU).
    tokens: HostBuffer<'a>,
    positions: HostBuffer<'a>,
    logits: HostBuffer<'a>,
    rec: Recorder<'a>,
    arena: DescriptorArena<'a>,
    /// Next position to fill.
    pub pos: u32,
    /// GPU time of the last forward call, ns.
    pub last_gpu_ns: Option<f64>,
    /// M9 debug capture (per-layer residual + expert ids of the last chunk).
    capture: Option<Capture<'a>>,
}

fn f32_buf<'a>(ctx: &'a DeviceContext, floats: u64) -> Result<DeviceBuffer<'a>> {
    DeviceBuffer::new(ctx, floats.max(4) * 4)
}

impl<'a, 'm> Session<'a, 'm> {
    pub fn new(ctx: &'a DeviceContext, model: &'m Model<'a>, profiles: &KernelProfiles, cfg: SessionConfig) -> Result<Self> {
        let c = &model.cfg;
        ensure!(cfg.max_batch >= 1 && cfg.ctx_len >= cfg.max_batch, "bad session config");
        let t = cfg.max_batch as u64;
        let ops = Ops::with_profile(ctx, GemvConfigs::default(), profiles, &model.gemv_shapes())?;
        let kv_bytes = cfg.ctx_len as u64 * c.kv_dim() as u64 * 4;
        let mut k_cache = Vec::with_capacity(c.n_layer as usize);
        let mut v_cache = Vec::with_capacity(c.n_layer as usize);
        for _ in 0..c.n_layer {
            k_cache.push(DeviceBuffer::new(ctx, kv_bytes)?);
            v_cache.push(DeviceBuffer::new(ctx, kv_bytes)?);
        }
        let sub = Submitter::new(ctx)?;
        let table = rope_table(cfg.ctx_len, c.head_dim, c.rope_base);
        let rope = DeviceBuffer::new(ctx, (table.len() * 8) as u64)?;
        sub.upload(&rope, bytemuck::cast_slice(&table))?;
        let slots = t * c.n_expert_used.max(1) as u64;
        let ffn_cols = (t * c.ffn as u64).max(slots * c.expert_ffn as u64);
        let s = Scratch {
            x: f32_buf(ctx, t * c.dim as u64)?,
            h: f32_buf(ctx, t * c.dim as u64)?,
            h2: f32_buf(ctx, t * c.dim as u64)?,
            q: f32_buf(ctx, t * c.q_dim() as u64)?,
            k: f32_buf(ctx, t * c.kv_dim() as u64)?,
            v: f32_buf(ctx, t * c.kv_dim() as u64)?,
            attn: f32_buf(ctx, t * c.q_dim() as u64)?,
            scores: f32_buf(ctx, t * c.n_head as u64 * cfg.ctx_len as u64)?,
            gate: f32_buf(ctx, ffn_cols)?,
            up: f32_buf(ctx, ffn_cols)?,
            router_logits: f32_buf(ctx, t * c.n_expert.max(1) as u64)?,
            expert_out: f32_buf(ctx, slots * c.dim as u64)?,
            expert_ids: f32_buf(ctx, slots)?,
            expert_w: f32_buf(ctx, slots)?,
        };
        Ok(Self {
            ctx,
            model,
            ops,
            k_cache,
            v_cache,
            rope,
            s,
            tokens: HostBuffer::zeroed(ctx, t * 4)?,
            positions: HostBuffer::zeroed(ctx, t * 4)?,
            logits: HostBuffer::zeroed(ctx, c.vocab as u64 * 4)?,
            rec: Recorder::new(ctx)?,
            arena: DescriptorArena::new(ctx),
            pos: 0,
            last_gpu_ns: None,
            capture: None,
            cfg,
        })
    }

    /// Copy each layer's residual output (and MoE expert ids) of the next forward chunks
    /// to host memory, readable with [`Self::captured_hidden`] / [`Self::captured_ids`].
    pub fn enable_capture(&mut self) -> Result<()> {
        let c = &self.model.cfg;
        let t = self.cfg.max_batch as u64;
        let l = c.n_layer as u64;
        self.capture = Some(Capture {
            hidden: HostBuffer::zeroed(self.ctx, l * t * c.dim as u64 * 4)?,
            ids: HostBuffer::zeroed(self.ctx, l * t * c.n_expert_used.max(1) as u64 * 4)?,
            t: 0,
        });
        Ok(())
    }

    /// Layer `li` residual output of the last chunk, `[T][dim]`.
    pub fn captured_hidden(&self, li: usize) -> &[f32] {
        let cap = self.capture.as_ref().expect("capture not enabled");
        let (t, d) = (self.cfg.max_batch as usize, self.model.cfg.dim as usize);
        &cap.hidden.as_slice::<f32>()[li * t * d..][..cap.t * d]
    }

    /// Layer `li` selected experts of the last chunk, `[T][k]`.
    pub fn captured_ids(&self, li: usize) -> &[u32] {
        let cap = self.capture.as_ref().expect("capture not enabled");
        let (t, k) = (self.cfg.max_batch as usize, self.model.cfg.n_expert_used.max(1) as usize);
        &cap.ids.as_slice::<u32>()[li * t * k..][..cap.t * k]
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    pub fn ctx_len(&self) -> u32 {
        self.cfg.ctx_len
    }

    /// Feed `tokens` (any length; chunked by `max_batch`) and return the logits of the
    /// last one.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "no tokens");
        ensure!(
            self.pos as usize + tokens.len() <= self.cfg.ctx_len as usize,
            "context full ({} + {} > {})",
            self.pos,
            tokens.len(),
            self.cfg.ctx_len
        );
        let mut gpu_ns = 0.0;
        for chunk in tokens.chunks(self.cfg.max_batch as usize) {
            gpu_ns += self.forward_chunk(chunk)?.unwrap_or(0.0);
        }
        self.last_gpu_ns = Some(gpu_ns);
        Ok(self.logits.as_slice::<f32>().to_vec())
    }

    fn forward_chunk(&mut self, tokens: &[u32]) -> Result<Option<f64>> {
        let c = self.model.cfg.clone();
        let t = tokens.len() as u32;
        let pos0 = self.pos;
        self.tokens.bytes_mut()[..tokens.len() * 4].copy_from_slice(bytemuck::cast_slice(tokens));
        let positions: Vec<u32> = (pos0..pos0 + t).collect();
        self.positions.bytes_mut()[..positions.len() * 4].copy_from_slice(bytemuck::cast_slice(&positions));

        self.arena.reset()?;
        self.rec.begin()?;
        let (ops, rec, ar, s, m) = (&self.ops, &mut self.rec, &mut self.arena, &self.s, self.model);
        let cap = self.capture.as_ref();
        let mb = self.cfg.max_batch as u64;
        let f = 4u64;
        let act = |b: &DeviceBuffer, width: u32| b.slice(0, t as u64 * width as u64 * f);
        let x = act(&s.x, c.dim);
        let h = act(&s.h, c.dim);
        let h2 = act(&s.h2, c.dim);
        let qb = act(&s.q, c.q_dim());
        let kb = act(&s.k, c.kv_dim());
        let vb = act(&s.v, c.kv_dim());
        let attn = act(&s.attn, c.q_dim());
        let pos = self.positions.slice(0, t as u64 * 4);
        let tok = self.tokens.slice(0, t as u64 * 4);

        let mm = |rec: &mut Recorder, ar: &mut DescriptorArena, w: &Weight, xin: BufferRange, y: BufferRange, cols: u32| {
            ops.gemv(rec, ar, w.q, w.buf.whole(), xin, y, None, w.n, w.k, cols, 1)
        };

        ops.get_rows(rec, ar, m.token_embd.q, m.token_embd.buf.whole(), tok, x, c.dim, t)?;
        rec.barrier();

        for (li, l) in m.layers.iter().enumerate() {
            // --- attention ---
            ops.rms_norm(rec, ar, x, l.attn_norm.buf.whole(), h, t, c.dim, c.eps)?;
            rec.barrier();
            mm(rec, ar, &l.q, h, qb, t)?;
            mm(rec, ar, &l.k, h, kb, t)?;
            mm(rec, ar, &l.v, h, vb, t)?;
            rec.barrier();
            ops.rms_norm(rec, ar, qb, l.q_norm.buf.whole(), qb, t * c.n_head, c.head_dim, c.eps)?;
            ops.rms_norm(rec, ar, kb, l.k_norm.buf.whole(), kb, t * c.n_kv_head, c.head_dim, c.eps)?;
            rec.barrier();
            ops.rope(rec, ar, qb, pos, self.rope.whole(), t, c.n_head, c.head_dim)?;
            ops.rope(rec, ar, kb, pos, self.rope.whole(), t, c.n_kv_head, c.head_dim)?;
            rec.barrier();
            let kv_off = pos0 as u64 * c.kv_dim() as u64 * f;
            let kv_len = t as u64 * c.kv_dim() as u64 * f;
            rec.copy(kb, self.k_cache[li].slice(kv_off, kv_len), kv_len);
            rec.copy(vb, self.v_cache[li].slice(kv_off, kv_len), kv_len);
            rec.barrier();
            ops.attention(
                rec,
                ar,
                qb,
                self.k_cache[li].whole(),
                self.v_cache[li].whole(),
                attn,
                s.scores.whole(),
                t,
                c.n_head,
                c.n_kv_head,
                c.head_dim,
                self.cfg.ctx_len,
                pos0,
            )?;
            rec.barrier();
            mm(rec, ar, &l.o, attn, h2, t)?;
            rec.barrier();
            ops.add(rec, ar, x, h2, t * c.dim)?;
            rec.barrier();

            // --- feed-forward ---
            ops.rms_norm(rec, ar, x, l.ffn_norm.buf.whole(), h, t, c.dim, c.eps)?;
            rec.barrier();
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    let g = s.gate.slice(0, t as u64 * c.ffn as u64 * f);
                    let u = s.up.slice(0, t as u64 * c.ffn as u64 * f);
                    mm(rec, ar, gate, h, g, t)?;
                    mm(rec, ar, up, h, u, t)?;
                    rec.barrier();
                    ops.swiglu(rec, ar, g, u, g, t * c.ffn)?;
                    rec.barrier();
                    mm(rec, ar, down, g, h2, t)?;
                    rec.barrier();
                    ops.add(rec, ar, x, h2, t * c.dim)?;
                }
                Ffn::Moe { router, gate, up, down } => {
                    let k = c.n_expert_used;
                    let slots = t * k;
                    let logits = s.router_logits.slice(0, t as u64 * c.n_expert as u64 * f);
                    let ids = s.expert_ids.slice(0, slots as u64 * 4);
                    let wts = s.expert_w.slice(0, slots as u64 * 4);
                    mm(rec, ar, router, h, logits, t)?;
                    rec.barrier();
                    ops.moe_route(rec, ar, logits, ids, wts, t, c.n_expert, k, true)?;
                    rec.barrier();
                    if let Some(cap) = cap {
                        let len = slots as u64 * 4;
                        rec.copy(ids, cap.ids.slice(li as u64 * mb * k as u64 * 4, len), len);
                    }
                    let width = slots as u64 * c.expert_ffn as u64 * f;
                    let g = s.gate.slice(0, width);
                    let u = s.up.slice(0, width);
                    ops.gemv(rec, ar, gate.q, gate.buf.whole(), h, g, Some(ids), gate.n, gate.k, slots, k)?;
                    ops.gemv(rec, ar, up.q, up.buf.whole(), h, u, Some(ids), up.n, up.k, slots, k)?;
                    rec.barrier();
                    ops.swiglu(rec, ar, g, u, g, slots * c.expert_ffn)?;
                    rec.barrier();
                    let y = s.expert_out.slice(0, slots as u64 * c.dim as u64 * f);
                    ops.gemv(rec, ar, down.q, down.buf.whole(), g, y, Some(ids), down.n, down.k, slots, 1)?;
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

        // Final norm + LM head for the last token only.
        let last = s.x.slice((t - 1) as u64 * c.dim as u64 * f, c.dim as u64 * f);
        let hn = s.h.slice(0, c.dim as u64 * f);
        ops.rms_norm(rec, ar, last, m.output_norm.buf.whole(), hn, 1, c.dim, c.eps)?;
        rec.barrier();
        ops.gemv(rec, ar, m.output.q, m.output.buf.whole(), hn, self.logits.whole(), None, m.output.n, m.output.k, 1, 1)?;
        let ns = rec.submit_wait()?;
        if let Some(cap) = self.capture.as_mut() {
            cap.t = t as usize;
        }
        self.pos += t;
        Ok(ns)
    }

    pub fn device(&self) -> &'a DeviceContext {
        self.ctx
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
