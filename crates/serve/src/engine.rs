//! The inference engine: one thread owns the device, model and session and runs every
//! request through it. Requests take one of the session's `n_seq` sequence slots; new ones
//! are prefilled as they arrive, then every active request advances one token per
//! `decode_batch` step (continuous batching).

use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

use vulkan_llm_gguf::tokenizer::Tokenizer;
use vulkan_llm_gguf::GgufFile;
use vulkan_llm_graph::{Model, ModelConfig, Session, SessionConfig};
use vulkan_llm_kernels::profile::KernelProfiles;
use vulkan_llm_runtime::DeviceContext;

use crate::sample::{SampleParams, Sampler};

/// One generation request (already tokenized).
pub struct Job {
    pub prompt: Vec<u32>,
    pub params: SampleParams,
    pub max_tokens: u32,
    pub stop: Vec<String>,
    pub events: Sender<Event>,
}

pub enum Event {
    /// Next piece of generated text.
    Text(String),
    Done(Finish),
    Error(String),
}

pub struct Finish {
    /// OpenAI finish_reason: "stop" (end of generation or a stop string) or "length".
    pub reason: &'static str,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

pub struct EngineConfig {
    pub session: SessionConfig,
    pub vram_budget: Option<u64>,
    pub tuned: bool,
}

/// Handle to the engine thread.
#[derive(Clone)]
pub struct Engine {
    tx: Sender<Job>,
    pub ctx_len: u32,
}

impl Engine {
    /// Load the model on a new thread; returns once it is ready to serve.
    pub fn start(gguf: GgufFile, tok: Arc<Tokenizer>, cfg: EngineConfig) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<u32>>();
        std::thread::Builder::new()
            .name("engine".into())
            .spawn(move || {
                if let Err(e) = run(gguf, tok, cfg, rx, &ready_tx) {
                    // Startup errors go back to `start`; later ones end the thread.
                    let msg = format!("{e:#}");
                    if ready_tx.send(Err(e)).is_err() {
                        log::error!("engine stopped: {msg}");
                    }
                }
            })?;
        let ctx_len = ready_rx.recv().context("engine thread exited during startup")??;
        Ok(Self { tx, ctx_len })
    }

    pub fn submit(&self, job: Job) -> Result<()> {
        self.tx.send(job).map_err(|_| anyhow::anyhow!("engine stopped"))
    }
}

/// A request holding a sequence slot.
struct Active {
    job: Job,
    sampler: Sampler,
    /// Last sampled token (the next decode input).
    last: u32,
    generated: u32,
    /// Bytes of an incomplete UTF-8 character.
    pending: Vec<u8>,
    /// Decoded text not yet sent: it may be the start of a stop string.
    held: String,
}

impl Active {
    fn send(&self, ev: Event) -> bool {
        self.job.events.send(ev).is_ok()
    }

    /// Take the sampled token `t`. Returns Some(finish reason) when the request is done;
    /// Some("") when the client has gone away.
    fn push(&mut self, t: u32, tok: &Tokenizer, room: bool) -> Option<&'static str> {
        if tok.is_eog(t) {
            return Some("stop");
        }
        self.sampler.accept(t);
        self.generated += 1;
        self.last = t;
        self.pending.extend(tok.token_bytes(t, false));
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                self.held.push_str(s);
                self.pending.clear();
            }
            Err(e) => {
                let ok = e.valid_up_to();
                self.held.push_str(std::str::from_utf8(&self.pending[..ok]).expect("valid prefix"));
                if e.error_len().is_some() {
                    self.held.push_str(&String::from_utf8_lossy(&self.pending[ok..]));
                    self.pending.clear();
                } else {
                    self.pending.drain(..ok);
                }
            }
        }
        // A complete stop string ends the request (text before it is sent, the rest dropped).
        if let Some(p) = self.job.stop.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            self.held.truncate(p);
            self.pending.clear();
            return Some("stop");
        }
        // Send all but a tail that could still grow into a stop string.
        let keep = self
            .held
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| self.job.stop.iter().any(|s| s.starts_with(&self.held[i..])))
            .unwrap_or(self.held.len());
        if keep > 0 {
            let out: String = self.held.drain(..keep).collect();
            if !self.send(Event::Text(out)) {
                return Some("");
            }
        }
        if self.generated >= self.job.max_tokens || !room {
            return Some("length");
        }
        None
    }

    /// Send what is left and the finish event.
    fn finish(mut self, reason: &'static str) {
        if reason.is_empty() {
            return;
        }
        let mut rest = std::mem::take(&mut self.held);
        rest.push_str(&String::from_utf8_lossy(&self.pending));
        if !rest.is_empty() {
            self.send(Event::Text(rest));
        }
        let (prompt_tokens, completion_tokens) = (self.job.prompt.len() as u32, self.generated);
        self.send(Event::Done(Finish { reason, prompt_tokens, completion_tokens }));
    }
}

fn run(gguf: GgufFile, tok: Arc<Tokenizer>, cfg: EngineConfig, rx: Receiver<Job>, ready: &Sender<Result<u32>>) -> Result<()> {
    let ctx = DeviceContext::bootstrap()?;
    if let Some(b) = cfg.vram_budget {
        ctx.memory.set_budget(b)?;
    }
    let profiles = if cfg.tuned { KernelProfiles::load_for(&ctx)? } else { KernelProfiles::empty() };
    let t = Instant::now();
    let reserve = Session::vram_estimate(&ModelConfig::from_gguf(&gguf)?, &cfg.session);
    let model = Model::load(&ctx, &gguf, reserve)?;
    drop(gguf);
    let n_seq = cfg.session.n_seq as usize;
    let mut session = Session::new(&ctx, &model, &profiles, cfg.session)?;
    log::info!("model loaded in {:.1}s; {}", t.elapsed().as_secs_f64(), ctx.memory_report());
    ctx.memory_check()?;
    let ctx_len = session.ctx_len();
    let vocab = model.cfg.vocab as usize;
    let _ = ready.send(Ok(ctx_len));

    let mut slots: Vec<Option<Active>> = (0..n_seq).map(|_| None).collect();
    let mut queue: VecDeque<Job> = VecDeque::new();
    let mut stats = Stats::default();
    loop {
        // Intake: block while idle, else take whatever arrived.
        if slots.iter().all(Option::is_none) && queue.is_empty() {
            match rx.recv() {
                Ok(j) => queue.push_back(j),
                Err(_) => return Ok(()),
            }
        }
        queue.extend(rx.try_iter());

        // Prefill new requests into free slots.
        while let Some(seq) = slots.iter().position(Option::is_none) {
            let Some(job) = queue.pop_front() else { break };
            if job.prompt.is_empty() || job.prompt.len() as u32 >= ctx_len {
                let _ = job.events.send(Event::Error(format!("prompt of {} tokens does not fit the context ({ctx_len})", job.prompt.len())));
                continue;
            }
            let t = Instant::now();
            session.reset_seq(seq as u32);
            let mut logits = match session.forward_seq(seq as u32, &job.prompt) {
                Ok(l) => l,
                Err(e) => {
                    let _ = job.events.send(Event::Error(format!("prefill failed: {e:#}")));
                    continue;
                }
            };
            stats.prefill(job.prompt.len(), t.elapsed().as_secs_f64());
            let mut a = Active { sampler: Sampler::new(job.params.clone()), job, last: 0, generated: 0, pending: Vec::new(), held: String::new() };
            let next = a.sampler.sample(&mut logits);
            let room = session.seq_pos(seq as u32) < ctx_len;
            match a.push(next, &tok, room) {
                Some(reason) => a.finish(reason),
                None => slots[seq] = Some(a),
            }
        }

        // One decode step over every active request.
        let rows: Vec<(u32, u32)> = slots.iter().enumerate().filter_map(|(s, a)| a.as_ref().map(|a| (s as u32, a.last))).collect();
        if rows.is_empty() {
            continue;
        }
        let t = Instant::now();
        let want_logits = rows.iter().any(|&(s, _)| slots[s as usize].as_ref().is_some_and(|a| a.sampler.params.needs_logits()));
        let result = match rows[..] {
            // One request: the reusable command buffer (no per-step recording).
            [(s, t)] => session.decode_one(s, t, want_logits).map(|n| (vec![n], if want_logits { session.last_logits(1).to_vec() } else { Vec::new() })),
            _ if want_logits => session.decode_batch_logits(&rows).map(|l| (Vec::new(), l)),
            _ => session.decode_batch(&rows).map(|n| (n, Vec::new())),
        };
        let (greedy, mut logits) = match result {
            Ok(r) => r,
            Err(e) => {
                log::error!("decode step failed: {e:#}");
                for a in slots.iter_mut().filter_map(Option::take) {
                    a.send(Event::Error(format!("decode failed: {e:#}")));
                }
                continue;
            }
        };
        stats.decode(rows.len(), t.elapsed().as_secs_f64());
        let t = Instant::now();
        let next: Vec<u32> = if !want_logits {
            greedy
        } else {
            // Rows are in slot order; sample them on parallel threads when there are several.
            let samplers: Vec<&mut Sampler> = slots.iter_mut().filter_map(|a| a.as_mut().map(|a| &mut a.sampler)).collect();
            let work = samplers.into_iter().zip(logits.chunks_mut(vocab));
            if rows.len() == 1 {
                work.map(|(s, l)| s.sample(l)).collect()
            } else {
                std::thread::scope(|sc| {
                    let hs: Vec<_> = work.map(|(s, l)| sc.spawn(move || s.sample(l))).collect();
                    hs.into_iter().map(|h| h.join().expect("sampler thread")).collect()
                })
            }
        };
        for (i, &(s, _)) in rows.iter().enumerate() {
            let a = slots[s as usize].as_mut().expect("active slot");
            let next = next[i];
            let room = session.seq_pos(s) < ctx_len;
            if let Some(reason) = a.push(next, &tok, room) {
                slots[s as usize].take().expect("active slot").finish(reason);
            }
        }
        stats.sample_s += t.elapsed().as_secs_f64();
        stats.maybe_log();
    }
}

/// Throughput counters, logged every ~10 s of activity.
#[derive(Default)]
struct Stats {
    since: Option<Instant>,
    prefill_tokens: usize,
    prefill_s: f64,
    decode_tokens: usize,
    decode_steps: usize,
    decode_s: f64,
    /// Host time sampling and emitting decode tokens.
    sample_s: f64,
}

impl Stats {
    fn prefill(&mut self, n: usize, s: f64) {
        self.since.get_or_insert_with(Instant::now);
        self.prefill_tokens += n;
        self.prefill_s += s;
    }

    fn decode(&mut self, rows: usize, s: f64) {
        self.since.get_or_insert_with(Instant::now);
        self.decode_tokens += rows;
        self.decode_steps += 1;
        self.decode_s += s;
    }

    fn maybe_log(&mut self) {
        if self.since.is_some_and(|t| t.elapsed().as_secs() >= 10) {
            log::info!(
                "prefill {} tok ({:.0} tok/s), decode {} tok in {} steps ({:.1} tok/s, mean batch {:.1}, {:.2} ms/step forward + {:.2} sampling)",
                self.prefill_tokens,
                self.prefill_tokens as f64 / self.prefill_s.max(1e-9),
                self.decode_tokens,
                self.decode_steps,
                self.decode_tokens as f64 / (self.decode_s + self.sample_s).max(1e-9),
                self.decode_tokens as f64 / self.decode_steps.max(1) as f64,
                self.decode_s * 1e3 / self.decode_steps.max(1) as f64,
                self.sample_s * 1e3 / self.decode_steps.max(1) as f64
            );
            *self = Self::default();
        }
    }
}
