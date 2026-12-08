//! M6 op set v1: pipelines for every inference op plus a method per op that records one
//! dispatch into a [`Recorder`]. The M7 graph executor records whole layers with these;
//! tests record a single op and compare with the CPU.
//!
//! Callers insert `rec.barrier()` between dependent ops.

use anyhow::{ensure, Context, Result};
use mafic_runtime::{
    shader, shared_memory_bytes, AsRange, BufferRange, DescriptorArena, DeviceBuffer, DeviceContext, KernelDesc, MemClass, Pipeline,
    Recorder, SUBGROUP_SIZE,
};

use std::collections::HashMap;

use crate::matmul::{GemmConfig, GemvConfig};
use crate::profile::KernelProfiles;
use crate::quant::{QType, QK};

/// Skips the cooperative-matrix speed check (A/B runs on emulated coopmat).
pub const FORCE_COOPMAT_ENV: &str = "MAFIC_FORCE_COOPMAT";

/// Whether the tensor-core GEMM is worth using on this device: false when it is more than
/// 4x slower than the scalar GEMM on a small q4k shape. Some drivers advertise cooperative
/// matrices on GPUs without matrix hardware and emulate them (the Radeon 680M, RDNA2: ~190x
/// slower than scalar), and there a single prefill submit outlasts the Windows 2 s GPU
/// timeout and resets the driver. Real tensor cores are faster or, at this tiny shape,
/// within submit overhead of scalar. Measured once per device per process.
fn coopmat_fast(ops: &mut Ops) -> Result<bool> {
    use std::sync::Mutex;
    use std::time::Instant;
    static CACHE: Mutex<Option<HashMap<String, bool>>> = Mutex::new(None);
    if std::env::var(FORCE_COOPMAT_ENV).is_ok_and(|v| v == "1") {
        return Ok(true);
    }
    let ctx = ops.ctx;
    let key = ctx.device_name().to_string_lossy().into_owned();
    let mut cache = CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(&fast) = cache.get_or_insert_with(HashMap::new).get(&key) {
        return Ok(fast);
    }
    // 64 x 256 x 1024: microseconds on real hardware, ~10 ms where coopmat is emulated.
    let (m, n, k) = (64u32, 256u32, 1024u32);
    let q = QType::Q4K;
    let w = DeviceBuffer::new(ctx, q.matrix_bytes(n as usize, k as usize) as u64)?;
    let a = DeviceBuffer::new(ctx, (m * k * 4) as u64)?;
    let c = DeviceBuffer::new(ctx, (m * n * 4) as u64)?;
    let time = |o: &Ops| -> Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..4 {
            let mut rec = Recorder::new(ctx)?;
            let mut arena = DescriptorArena::new(ctx);
            rec.begin()?;
            o.gemm_q(&mut rec, &mut arena, q, w.whole(), a.whole(), c.whole(), None, m, n, k, 1, false)?;
            let t = Instant::now();
            rec.submit_wait()?;
            best = best.min(t.elapsed().as_secs_f64());
        }
        Ok(best)
    };
    let t_cm = time(ops)?;
    let cm = ops.gemm_cm.take();
    let t_sc = time(ops);
    ops.gemm_cm = cm;
    let t_sc = t_sc?;
    let fast = t_cm <= 4.0 * t_sc;
    if fast {
        log::debug!("coopmat GEMM {:.3} ms vs scalar {:.3} ms: using tensor cores", t_cm * 1e3, t_sc * 1e3);
    } else {
        log::warn!(
            "cooperative matrices on {key} look emulated (GEMM {:.2} ms vs scalar {:.3} ms): prefill uses the scalar GEMM ({FORCE_COOPMAT_ENV}=1 to override)",
            t_cm * 1e3,
            t_sc * 1e3
        );
    }
    cache.get_or_insert_with(HashMap::new).insert(key, fast);
    Ok(fast)
}

fn push(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn pipeline<'a>(
    ctx: &'a DeviceContext,
    name: &str,
    buffers: u32,
    push_bytes: u32,
    spec: &[(u32, u32)],
    subgroup32: bool,
    wg: u32,
) -> Result<Pipeline<'a>> {
    Pipeline::new(
        ctx,
        &KernelDesc {
            shader: shader(name).with_context(|| format!("{name} not embedded"))?,
            storage_buffers: buffers,
            push_constant_bytes: push_bytes,
            spec_constants: spec,
            required_subgroup_size: subgroup32.then_some(SUBGROUP_SIZE),
            workgroup_size_x: wg,
        },
    )
}

/// The first of `candidates` for spec constant `id` (on top of `base`) whose shared memory
/// fits the device (M16: 48 KiB on the 4090, 32 KiB on the Radeon 680M). Candidates are
/// ordered fastest first; the 4090 always gets the first.
fn fit_spec(ctx: &DeviceContext, name: &str, base: &[(u32, u32)], id: u32, candidates: &[u32]) -> Result<Vec<(u32, u32)>> {
    let sh = shader(name).with_context(|| format!("{name} not embedded"))?;
    let limit = u64::from(ctx.max_shared_memory());
    for &c in candidates {
        let mut spec = base.to_vec();
        spec.push((id, c));
        let bytes = shared_memory_bytes(sh, &spec)?;
        if bytes <= limit {
            if c != candidates[0] {
                log::info!("{name}: spec {id}={c} ({bytes} bytes of shared memory) to fit this device's {limit}");
            }
            return Ok(spec);
        }
    }
    anyhow::bail!("{name}: no configuration fits {limit} bytes of shared memory")
}

/// x staging chunk of `gemv_q*` (spec constant 3), largest first.
const GEMV_XCHUNKS: [u32; 4] = [2048, 1024, 512, 256];
/// KV tile of `attn_prefill*` (spec constant 0), largest first.
const ATTN_PREFILL_BKV: [u32; 2] = [32, 16];

fn attn_prefill_pipeline<'a>(ctx: &'a DeviceContext, name: &str) -> Result<Pipeline<'a>> {
    let spec = fit_spec(ctx, name, &[], 0, &ATTN_PREFILL_BKV)?;
    pipeline(ctx, name, 6, 16, &spec, false, 128)
}

/// Elementwise kernels: 256 threads, grid-strided, capped grid.
const EW_WG: u32 = 256;
const EW_MAX_GROUPS: u32 = 4096;
/// Attention / norm / router workgroup.
const ROW_WG: u32 = 128;
/// Argmax: one workgroup over the whole vocabulary.
const ARGMAX_WG: u32 = 1024;
/// Split-KV attention: KV slices per (token, kv head). Fixed so the grid does not depend on
/// the step (reusable decode command buffer); empty slices cost one tiny workgroup.
const ATTN_SPLITS: u32 = 32;
/// Chunks of at least this many query tokens use the query-block (prefill) attention.
const ATTN_PREFILL_MIN: u32 = 16;
/// Prefill GEMM tiles (scalar FP32; 256 threads). Grouped MoE tiles are shorter in M:
/// at 512 tokens Ã— top-8 over 128 experts an expert sees ~32 rows.
const GEMM_Q_DENSE: GemmConfig = GemmConfig { bm: 64, bn: 64, bk: 32, tm: 4, tn: 4 };
const GEMM_Q_GROUPED: GemmConfig = GemmConfig { bm: 32, bn: 64, bk: 32, tm: 2, tn: 4 };
/// Tensor-core GEMM tile (fixed in gemm_qcm.glsl; tm/tn unused).
const GEMM_CM: GemmConfig = GemmConfig { bm: 32, bn: 128, bk: 64, tm: 1, tn: 1 };
const GEMM_CM_GROUPED: GemmConfig = GemmConfig { bm: 32, bn: 128, bk: 64, tm: 1, tn: 1 };

fn ew_groups(n: u32) -> u32 {
    n.div_ceil(EW_WG).clamp(1, EW_MAX_GROUPS)
}

/// `gemv_q_*` interface: bindings W, X, Y, Ids, G, Map; push n, k, x_div, use_ids, accumulate,
/// xmode, eps, use_map, cols, grouped (shaders/gemv_q.glsl, gemv_q_q4k.comp, emap.glsl,
/// gemv_cols.glsl).
pub const GEMV_BUFFERS: u32 = 6;
pub const GEMV_PUSH_BYTES: u32 = 40;
/// M13 multi-column GEMV: columns per workgroup when a GEMV runs over several columns (dense
/// batched decode) or over expert-grouped slots ([`Ops::gemv_grouped`]). Each weight block is
/// read once for up to this many columns. x is staged per column (8 KiB each), so 4 is the
/// most that fits the 48 KiB shared-memory limit with room to spare. Devices with 32 KiB
/// (the Radeon 680M) stage 1024-value chunks instead ([`GEMV_XCHUNKS`], `fit_spec`).
///
/// It only pays when the weights don't stay in L2 across columns. 30B decode at B=8
/// (4090): the LM head (255 MB) drops 2.34 → 1.05 ms, but the dense attention projections
/// (≤ 9 MB each, L2-resident) go 6.2 → 8.3 ms and the expert-grouped MoE GEMVs 12.8 → 15.1
/// ms. Those per-column GEMVs are ALU/latency-bound (the kernel still unpacks weights once
/// per column), and 32 KiB of shared memory per workgroup cuts occupancy. Hence
/// [`GEMV_MULTI_MIN_BYTES`]; the session does not use [`Ops::gemv_grouped`].
pub const GEMV_NCOL: u32 = 4;
/// Dense GEMVs over several columns use [`GEMV_NCOL`] columns per workgroup only when the
/// weights are at least this large (well beyond the 4090's 72 MB L2).
pub const GEMV_MULTI_MIN_BYTES: u64 = 128 << 20;
/// Int8 MoE GEMV (`gemv_dot.glsl`): slots per expert tile, workgroup size, rows per lane,
/// push constants (n, k, x_div, use_ids, accumulate, use_map, cols, grouped).
pub const DOT_NCOL: u32 = 8;
const DOT_WG: u32 = 128;
/// Rows per lane [Q4_K, Q6_K] (30B B=8 on the 4090: Q4_K gate|up 7.7 → 4.3 ms going 1 → 2,
/// Q6_K down 2.2 → 1.6 ms going 2 → 1). MAFIC_DOT_RPL overrides both.
const DOT_ROWS_PER_LANE: [u32; 2] = [2, 1];
const DOT_PUSH_BYTES: u32 = 36;
/// `gemm_q_*` / `gemm_qcm_*` interface: bindings W, A, C, G, Map, Part; push m, n, k, x_div,
/// grouped, accumulate, use_map, ksplit (the scalar GEMM ignores Part and ksplit).
const GEMM_BUFFERS: u32 = 6;
const GEMM_PUSH_BYTES: u32 = 32;

/// Dense tensor-core GEMMs with fewer workgroups than this split K across workgroups
/// (`gemm_qcm` ksplit + `splitk_reduce`). At m = 8–16 rows (batched decode) a 512-wide
/// projection is otherwise 4 workgroups on a 128-SM GPU.
const SPLITK_TARGET_WGS: u32 = 256;
/// Split-K partials scratch, owned by [`Ops`] (counted in the session's VRAM estimate).
pub const SPLITK_SCRATCH_BYTES: u64 = 8 << 20;
/// Caps the K split (1 disables split-K; experiments).
const SPLITK_ENV: &str = "MAFIC_SPLITK";

/// M13 expert residency for one MoE projection pass (shaders/emap.glsl): `map` holds the
/// layer's `n_expert` u32 entries (index in the bound weights, bit 31 = cold) and `pass`
/// selects which experts this dispatch computes.
#[derive(Clone, Copy)]
pub struct EMap {
    pub map: BufferRange,
    pub pass: EPass,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EPass {
    /// Experts resident in the bound (VRAM pool) weights.
    Hot = 1,
    /// Cold experts (bound weights: pinned host memory or a VRAM slot holding them).
    Cold = 2,
}

/// Bit 31 of an expert map entry: the expert is cold.
pub const EMAP_COLD: u32 = 1 << 31;

/// GEMV input transform (fused into the GEMV's x loads; shaders/gemv_xin.glsl).
#[derive(Clone, Copy)]
pub enum XIn {
    Plain,
    /// RMS norm with `weight` (k floats): computes `W Â· rmsnorm(x)`.
    RmsNorm { weight: BufferRange, eps: f32 },
    /// `x` rows are fused `[gate | up]` (2k floats): computes `W Â· (silu(gate) Â· up)`.
    SwiGlu,
}

/// Per-type GEMV configs (M6a: from the autotune profile; defaults otherwise).
#[derive(Debug, Clone, Copy)]
pub struct GemvConfigs {
    pub f32: GemvConfig,
    pub q4k: GemvConfig,
    pub q6k: GemvConfig,
}

impl Default for GemvConfigs {
    fn default() -> Self {
        let c = GemvConfig { wg_size: 128, rows: 1 };
        Self { f32: c, q4k: c, q6k: c }
    }
}

impl GemvConfigs {
    pub fn get(&self, q: QType) -> GemvConfig {
        match q {
            QType::F32 => self.f32,
            QType::Q4K => self.q4k,
            QType::Q6K => self.q6k,
        }
    }
}

pub struct Ops<'a> {
    ctx: &'a DeviceContext,
    gemv_cfg: GemvConfigs,
    /// Pipelines per distinct (type, config): one column per workgroup, and
    /// [`GEMV_NCOL`] columns; index 0..3 are the per-type defaults.
    gemv: Vec<(QType, GemvConfig, Pipeline<'a>, Pipeline<'a>)>,
    /// Tuned (type, n, k) â†’ index into `gemv` (M6a).
    gemv_by_shape: HashMap<(QType, u32, u32), usize>,
    get_rows: [Pipeline<'a>; 3],
    dequant: [Pipeline<'a>; 2],
    rms_norm: Pipeline<'a>,
    rope: Pipeline<'a>,
    attention: Pipeline<'a>,
    attn_split: Pipeline<'a>,
    attn_merge: Pipeline<'a>,
    attn_prefill: Pipeline<'a>,
    moe_route: Pipeline<'a>,
    swiglu: Pipeline<'a>,
    add: Pipeline<'a>,
    moe_combine: Pipeline<'a>,
    kv_store: Pipeline<'a>,
    argmax: Pipeline<'a>,
    qk_norm_rope: Pipeline<'a>,
    swiglu_fused: Pipeline<'a>,
    /// Prefill GEMM per weight type: [dense tile, grouped (MoE) tile].
    gemm_q: [[Pipeline<'a>; 2]; 3],
    /// Tensor-core prefill GEMM per weight type, [dense 32×128, grouped 32×128, dense
    /// split-K], when the device has cooperative matrices; used instead of `gemm_q`.
    gemm_cm: Option<[[Pipeline<'a>; 3]; 3]>,
    moe_group: Pipeline<'a>,
    /// Int8 MoE GEMV ([`Ops::gemv_dot_grouped`]) on devices with accelerated 4×8-bit dot
    /// products: `quant_q8`, the [Q4_K, Q6_K] GEMVs, and their rows per lane.
    gemv_dot: Option<(Pipeline<'a>, [Pipeline<'a>; 2], [u32; 2])>,
    /// KV kernels use an f16 cache ([`Ops::enable_kv_f16`]).
    kv_f16: bool,
    /// Dense split-K for the tensor-core GEMM: reduce kernel, partials scratch (tensor-core
    /// devices only), and the cap on slices ([`SPLITK_ENV`]).
    splitk_reduce: Pipeline<'a>,
    splitk_buf: Option<DeviceBuffer<'a>>,
    splitk_max: u32,
}

fn qi(q: QType) -> usize {
    match q {
        QType::F32 => 0,
        QType::Q4K => 1,
        QType::Q6K => 2,
    }
}

impl<'a> Ops<'a> {
    /// Ops with fixed per-type GEMV configs (no profile).
    pub fn new(ctx: &'a DeviceContext, gemv_cfg: GemvConfigs) -> Result<Self> {
        Self::with_profile(ctx, gemv_cfg, &KernelProfiles::empty(), &[])
    }

    /// Ops whose GEMVs for the listed `(type, n, k)` shapes use the profile's tuned
    /// config (exact or nearest row); other shapes use `gemv_cfg`.
    pub fn with_profile(
        ctx: &'a DeviceContext,
        gemv_cfg: GemvConfigs,
        profiles: &KernelProfiles,
        gemv_shapes: &[(QType, u32, u32)],
    ) -> Result<Self> {
        let g = |q: QType, c: GemvConfig| -> Result<(QType, GemvConfig, Pipeline<'a>, Pipeline<'a>)> {
            ensure!(c.wg_size % SUBGROUP_SIZE == 0 && c.rows > 0, "bad GEMV config {c:?}");
            let name = format!("gemv_q_{}", q.label());
            let p = |ncol: u32| -> Result<Pipeline<'a>> {
                let spec = fit_spec(ctx, &name, &[(0, c.wg_size), (1, c.rows), (2, ncol)], 3, &GEMV_XCHUNKS)?;
                pipeline(ctx, &name, GEMV_BUFFERS, GEMV_PUSH_BYTES, &spec, true, c.wg_size)
            };
            Ok((q, c, p(1)?, p(GEMV_NCOL)?))
        };
        let mut gemv = vec![
            g(QType::F32, gemv_cfg.f32)?,
            g(QType::Q4K, gemv_cfg.q4k)?,
            g(QType::Q6K, gemv_cfg.q6k)?,
        ];
        let mut gemv_by_shape = HashMap::new();
        for &(q, n, k) in gemv_shapes {
            let sel = profiles.gemv_q(q, n, k, gemv_cfg.get(q));
            let idx = match gemv.iter().position(|(gq, gc, ..)| *gq == q && *gc == sel.config) {
                Some(i) => i,
                None => {
                    gemv.push(g(q, sel.config)?);
                    gemv.len() - 1
                }
            };
            log::debug!("gemv_q {} n={n} k={k}: {:?} ({:?})", q.label(), sel.config, sel.source);
            gemv_by_shape.insert((q, n, k), idx);
        }
        let gr = |name: &str| pipeline(ctx, name, 3, 4, &[], true, SUBGROUP_SIZE);
        let gq = |name: &str| -> Result<[Pipeline<'a>; 2]> {
            let p = |t: &GemmConfig| {
                let spec = [(0, t.wg_size()), (1, t.bm), (2, t.bn), (3, t.bk), (4, t.tm), (5, t.tn)];
                pipeline(ctx, name, GEMM_BUFFERS, GEMM_PUSH_BYTES, &spec, false, t.wg_size())
            };
            Ok([p(&GEMM_Q_DENSE)?, p(&GEMM_Q_GROUPED)?])
        };
        let dq = |name: &str| pipeline(ctx, name, 2, 4, &[(0, EW_WG)], false, EW_WG);
        let ew = |name: &str, buffers: u32, push_bytes: u32| {
            pipeline(ctx, name, buffers, push_bytes, &[(0, EW_WG)], false, EW_WG)
        };
        let row = |name: &str, buffers: u32, push_bytes: u32| {
            pipeline(ctx, name, buffers, push_bytes, &[(0, ROW_WG)], true, ROW_WG)
        };
        let mut ops = Self {
            ctx,
            gemv_cfg,
            gemv,
            gemv_by_shape,
            get_rows: [gr("get_rows_f32")?, gr("get_rows_q4k")?, gr("get_rows_q6k")?],
            dequant: [dq("dequant_f16_q4k")?, dq("dequant_f16_q6k")?],
            rms_norm: row("rms_norm", 3, 8)?,
            rope: pipeline(ctx, "rope", 3, 8, &[], false, 64)?,
            attention: row("attention", 7, 20)?,
            attn_split: pipeline(ctx, "attn_split", 6, 16, &[], true, 128)?,
            attn_merge: pipeline(ctx, "attn_merge", 2, 4, &[], false, 128)?,
            attn_prefill: attn_prefill_pipeline(ctx, "attn_prefill")?,
            moe_route: row("moe_route", 3, 12)?,
            swiglu: ew("swiglu", 3, 4)?,
            add: ew("add", 2, 4)?,
            moe_combine: ew("moe_combine", 3, 8)?,
            kv_store: ew("kv_store", 6, 4)?,
            argmax: pipeline(ctx, "argmax", 2, 4, &[(0, ARGMAX_WG)], true, ARGMAX_WG)?,
            qk_norm_rope: pipeline(ctx, "qk_norm_rope", 10, 16, &[], true, 64)?,
            swiglu_fused: ew("swiglu_fused", 2, 8)?,
            gemm_q: [gq("gemm_q_f32")?, gq("gemm_q_q4k")?, gq("gemm_q_q6k")?],
            gemm_cm: if ctx.coopmat_f16 {
                let p = |name: &str| pipeline(ctx, name, GEMM_BUFFERS, GEMM_PUSH_BYTES, &[], true, 256);
                // Spec constant 0 = SPLITK (gemm_qcm.glsl).
                let s = |name: &str| pipeline(ctx, name, GEMM_BUFFERS, GEMM_PUSH_BYTES, &[(0, 1)], true, 256);
                Some([
                    [p("gemm_qcm_f32")?, p("gemm_qcm_g_f32")?, s("gemm_qcm_f32")?],
                    [p("gemm_qcm_q4k")?, p("gemm_qcm_g_q4k")?, s("gemm_qcm_q4k")?],
                    [p("gemm_qcm_q6k")?, p("gemm_qcm_g_q6k")?, s("gemm_qcm_q6k")?],
                ])
            } else {
                None
            },
            moe_group: pipeline(ctx, "moe_group", 2, 16, &[], false, 1024)?,
            gemv_dot: if ctx.int_dot4x8 {
                let env_rpl: Option<u32> = std::env::var("MAFIC_DOT_RPL").ok().and_then(|v| v.parse().ok());
                // MAFIC_DOT_XLO=0: q plane only (llama.cpp q8_1 precision; A/B).
                let xlo: u32 = std::env::var("MAFIC_DOT_XLO").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
                let rpl = DOT_ROWS_PER_LANE.map(|r| env_rpl.unwrap_or(r));
                let p = |name: &str, rpl: u32| {
                    let spec = [(0, DOT_WG), (1, rpl), (2, DOT_NCOL), (3, xlo)];
                    pipeline(ctx, name, GEMV_BUFFERS, DOT_PUSH_BYTES, &spec, true, DOT_WG)
                };
                Some((pipeline(ctx, "quant_q8", 4, 16, &[], true, 256)?, [p("gemv_dot_q4k", rpl[0])?, p("gemv_dot_q6k", rpl[1])?], rpl))
            } else {
                None
            },
            kv_f16: false,
            splitk_reduce: ew("splitk_reduce", 2, 12)?,
            splitk_buf: if ctx.coopmat_f16 {
                Some(DeviceBuffer::new_class(ctx, SPLITK_SCRATCH_BYTES, MemClass::Activations)?)
            } else {
                None
            },
            splitk_max: std::env::var(SPLITK_ENV).ok().and_then(|v| v.parse().ok()).unwrap_or(64),
        };
        if ops.gemm_cm.is_some() && !coopmat_fast(&mut ops)? {
            ops.disable_coopmat();
        }
        Ok(ops)
    }

    /// K slices for a dense tensor-core GEMM: enough to reach [`SPLITK_TARGET_WGS`]
    /// workgroups, dividing K into whole 256-value blocks, with partials fitting the scratch.
    fn ksplit(&self, m: u32, n: u32, k: u32, cfg: GemmConfig) -> u32 {
        let Some(buf) = &self.splitk_buf else { return 1 };
        let wgs = n.div_ceil(cfg.bn) * m.div_ceil(cfg.bm);
        let want = (SPLITK_TARGET_WGS / wgs.max(1)).min(self.splitk_max);
        let nb = k / QK as u32;
        (2..=want.min(nb))
            .filter(|&s| nb % s == 0 && u64::from(s) * u64::from(m) * u64::from(n) * 4 <= buf.size)
            .max()
            .unwrap_or(1)
    }

    pub fn gemv_configs(&self) -> GemvConfigs {
        self.gemv_cfg
    }

    /// `y[c, 0..n] = W[e(c)] Â· x[c / x_div, 0..k]` for `columns` columns. `ids` selects
    /// the expert per column (MoE); without it all columns use matrix 0.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        x: BufferRange,
        y: BufferRange,
        ids: Option<BufferRange>,
        n: u32,
        k: u32,
        columns: u32,
        x_div: u32,
    ) -> Result<()> {
        self.gemv_ex(rec, arena, q, w, x, XIn::Plain, y, ids, n, k, columns, x_div, false)
    }

    /// General GEMV: `y[c] (+)= W[e(c)] Â· xin(x[c / x_div])` with an input transform
    /// ([`XIn`]: RMS norm or SwiGLU fused into the GEMV) and optional accumulation
    /// (`y +=`, a fused residual add).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_ex(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        x: BufferRange,
        xin: XIn,
        y: BufferRange,
        ids: Option<BufferRange>,
        n: u32,
        k: u32,
        columns: u32,
        x_div: u32,
        accumulate: bool,
    ) -> Result<()> {
        self.gemv_mapped(rec, arena, q, w, x, xin, y, ids, None, n, k, columns, x_div, accumulate)
    }

    /// [`Self::gemv_ex`] with M13 expert residency: with `emap` (requires `ids`), only the
    /// columns whose expert is in `emap.pass` are computed, reading `w` at the mapped index.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_mapped(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        x: BufferRange,
        xin: XIn,
        y: BufferRange,
        ids: Option<BufferRange>,
        emap: Option<EMap>,
        n: u32,
        k: u32,
        columns: u32,
        x_div: u32,
        accumulate: bool,
    ) -> Result<()> {
        ensure!(k as usize % QK == 0, "gemv: K={k} must be a multiple of {QK}");
        ensure!(emap.is_none() || ids.is_some(), "gemv: an expert map needs expert ids");
        ensure!(x_div >= 1 && columns >= 1, "gemv: bad columns/x_div");
        // Dense over several columns with weights too big for L2: GEMV_NCOL columns per
        // workgroup (weights read once per workgroup instead of once per column).
        let multi = ids.is_none() && columns > 1 && w.range >= GEMV_MULTI_MIN_BYTES;
        self.gemv_cols(rec, arena, q, w, x, xin, y, ids, emap, n, k, columns, x_div, accumulate, multi)
    }

    /// [`Self::gemv_mapped`] choosing the column layout: `multi` (dense only) computes
    /// [`GEMV_NCOL`] columns per workgroup whatever the weight size (tests, A/B).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_cols(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        x: BufferRange,
        xin: XIn,
        y: BufferRange,
        ids: Option<BufferRange>,
        emap: Option<EMap>,
        n: u32,
        k: u32,
        columns: u32,
        x_div: u32,
        accumulate: bool,
        multi: bool,
    ) -> Result<()> {
        ensure!(!multi || ids.is_none(), "gemv: multi-column dense only (use gemv_grouped)");
        let grid_y = if multi { columns.div_ceil(GEMV_NCOL) } else { columns };
        self.gemv_dispatch(rec, arena, q, w, x, xin, y, ids, emap, n, k, columns, x_div, accumulate, multi, 0, grid_y)
    }

    /// M13 batched decode over MoE slots grouped by expert ([`Self::moe_group_gemv`], tiles
    /// of [`GEMV_NCOL`] slots): `y[s] (+)= W[e(s)] Â· xin(x[s / x_div])` for every slot `s <
    /// slots`, reading each expert's weights once per tile instead of once per slot. With
    /// `emap`, only the experts of that residency pass.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_grouped(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        x: BufferRange,
        xin: XIn,
        y: BufferRange,
        groups: (BufferRange, u32),
        emap: Option<EMap>,
        n: u32,
        k: u32,
        slots: u32,
        x_div: u32,
        accumulate: bool,
    ) -> Result<()> {
        ensure!(k as usize % QK == 0, "gemv: K={k} must be a multiple of {QK}");
        ensure!(x_div >= 1 && slots >= 1, "gemv: bad slots/x_div");
        let (grp, experts) = groups;
        ensure!(experts >= 1 && experts <= 256, "gemv_grouped: 1..=256 experts");
        let grid_y = moe_tile_cap(slots, experts, GEMV_NCOL);
        self.gemv_dispatch(rec, arena, q, w, x, xin, y, Some(grp), emap, n, k, slots, x_div, accumulate, true, experts, grid_y)
    }

    /// Whether the int8 MoE GEMV ([`Self::quant_q8`] + [`Self::gemv_dot_grouped`]) is available.
    pub fn has_gemv_dot(&self) -> bool {
        self.gemv_dot.is_some()
    }

    /// Quantize `rows` activation rows of `k` values (after `xin`) to int8 for
    /// [`Self::gemv_dot_grouped`]: `qs` gets k bytes per row ([`q8_bytes`]), `ds` a (scale, Σx)
    /// f32 pair per 32 values ([`q8_scale_bytes`]).
    #[allow(clippy::too_many_arguments)]
    pub fn quant_q8(&self, rec: &mut Recorder, arena: &mut DescriptorArena, x: BufferRange, xin: XIn, qs: BufferRange, ds: BufferRange, rows: u32, k: u32) -> Result<()> {
        let Some((p, ..)) = &self.gemv_dot else { anyhow::bail!("quant_q8: no int8 dot product on this device") };
        ensure!(k as usize % QK == 0, "quant_q8: K={k} must be a multiple of {QK}");
        let (mode, g, eps) = match xin {
            XIn::Plain => (0u32, x, 0f32),
            XIn::RmsNorm { weight, eps } => (1, weight, eps),
            XIn::SwiGlu => (2, x, 0.0),
        };
        let set = arena.bind(p, &[x, g, qs, ds])?;
        rec.dispatch(p, set, [rows, 1, 1], &push(&[k, mode, eps.to_bits(), rows]))
    }

    /// Int8 MoE GEMV over slots grouped by expert ([`Self::moe_group_dot`], tiles of
    /// [`DOT_NCOL`] slots): `y[s] (+)= W[e(s)] · x[s / x_div]` with x from [`Self::quant_q8`].
    /// Each weight block is unpacked once per tile; every slot of the tile costs only packed
    /// int8 dot products. Not bit-exact (x is rounded to int8 per 32 values, as llama.cpp's
    /// mmvq does): tensor-core sessions only. Q4_K and Q6_K weights.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_dot_grouped(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        xq: (BufferRange, BufferRange),
        y: BufferRange,
        groups: (BufferRange, u32),
        emap: Option<EMap>,
        n: u32,
        k: u32,
        slots: u32,
        x_div: u32,
        accumulate: bool,
    ) -> Result<()> {
        let Some((_, pipes, rpl)) = &self.gemv_dot else { anyhow::bail!("gemv_dot: no int8 dot product on this device") };
        ensure!(k as usize % QK == 0, "gemv_dot: K={k} must be a multiple of {QK}");
        ensure!(x_div >= 1 && slots >= 1, "gemv_dot: bad slots/x_div");
        let (grp, experts) = groups;
        ensure!(experts >= 1 && experts <= 256, "gemv_dot: 1..=256 experts");
        let (ti, items) = match q {
            QType::Q4K => (0, k / QK as u32 * 4),
            QType::Q6K => (1, k / QK as u32 * 8),
            QType::F32 => anyhow::bail!("gemv_dot: quantized weights only"),
        };
        // Rows side by side per subgroup: 32 / (largest power of two ≤ 32 dividing items).
        let rsg = 32 / (items & items.wrapping_neg()).min(32);
        let (p, rpl) = (&pipes[ti], rpl[ti]);
        let rows_per_wg = DOT_WG / SUBGROUP_SIZE * rsg * rpl;
        let (xs, ds) = xq;
        let set = arena.bind(p, &[w, xs, y, grp, ds, emap.map_or(w, |m| m.map)])?;
        // The residual plane follows the q plane of the slots / x_div quantized rows.
        let lo4 = slots / x_div * (k / 16);
        let pc = [n, k, x_div, 0, accumulate as u32, emap.map_or(0, |m| m.pass as u32), slots, experts, lo4];
        rec.dispatch(p, set, [n.div_ceil(rows_per_wg), moe_tile_cap(slots, experts, DOT_NCOL), 1], &push(&pc))
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_dispatch(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        x: BufferRange,
        xin: XIn,
        y: BufferRange,
        ids: Option<BufferRange>,
        emap: Option<EMap>,
        n: u32,
        k: u32,
        cols: u32,
        x_div: u32,
        accumulate: bool,
        multi: bool,
        grouped: u32,
        grid_y: u32,
    ) -> Result<()> {
        let idx = self.gemv_by_shape.get(&(q, n, k)).copied().unwrap_or(qi(q));
        let (_, cfg, p1, pn) = &self.gemv[idx];
        let p = if multi { pn } else { p1 };
        let (mode, g, eps) = match xin {
            XIn::Plain => (0u32, w, 0f32),
            XIn::RmsNorm { weight, eps } => (1, weight, eps),
            XIn::SwiGlu => (2, w, 0.0),
        };
        let set = arena.bind(p, &[w, x, y, ids.unwrap_or(w), g, emap.map_or(w, |m| m.map)])?;
        let groups_x = n.div_ceil(cfg.rows_per_workgroup());
        let use_ids = (ids.is_some() && grouped == 0) as u32;
        let pc = [n, k, x_div, use_ids, accumulate as u32, mode, eps.to_bits(), emap.map_or(0, |m| m.pass as u32), cols, grouped];
        rec.dispatch(p, set, [groups_x, grid_y, 1], &push(&pc))
    }

    /// `out[t, :] = dequant(W[ids[t], :])` (row width k).
    #[allow(clippy::too_many_arguments)]
    pub fn get_rows(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        ids: BufferRange,
        out: BufferRange,
        k: u32,
        tokens: u32,
    ) -> Result<()> {
        ensure!(k as usize % QK == 0, "get_rows: K={k} must be a multiple of {QK}");
        let p = &self.get_rows[qi(q)];
        let set = arena.bind(p, &[w, ids, out])?;
        rec.dispatch(p, set, [k / QK as u32, tokens, 1], &push(&[k]))
    }

    /// Dequantize `blocks` 256-element blocks of `w` into packed f16 `out`.
    pub fn dequant_f16(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        out: BufferRange,
        blocks: u32,
    ) -> Result<()> {
        let p = match q {
            QType::Q4K => &self.dequant[0],
            QType::Q6K => &self.dequant[1],
            QType::F32 => anyhow::bail!("dequant_f16: f32 weights need no dequant"),
        };
        let set = arena.bind(p, &[w, out])?;
        let groups = (blocks * 32).div_ceil(EW_WG).clamp(1, 65535);
        rec.dispatch(p, set, [groups, 1, 1], &push(&[blocks]))
    }

    /// RMS norm over `rows` rows of `width` with a shared `width`-long weight.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        x: BufferRange,
        w: BufferRange,
        out: BufferRange,
        rows: u32,
        width: u32,
        eps: f32,
    ) -> Result<()> {
        let set = arena.bind(&self.rms_norm, &[x, w, out])?;
        rec.dispatch(&self.rms_norm, set, [rows, 1, 1], &push(&[width, eps.to_bits()]))
    }

    /// NeoX RoPE in place on `x[tokens][heads][head_dim]` using `pos[tokens]` and the
    /// cos/sin table (see [`rope_table`]).
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        x: BufferRange,
        pos: BufferRange,
        table: BufferRange,
        tokens: u32,
        heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let set = arena.bind(&self.rope, &[x, pos, table])?;
        rec.dispatch(&self.rope, set, [tokens * heads, 1, 1], &push(&[heads, head_dim]))
    }

    /// Floats of `scores` scratch that [`Self::attention`] needs for any call of up to
    /// `tokens` rows (upper bound over its paths).
    pub fn attention_scratch_floats(tokens: u32, heads: u32, head_dim: u32, ctx_len: u32) -> u64 {
        let naive = tokens as u64 * heads as u64 * ctx_len as u64;
        let split = tokens as u64 * heads as u64 * ATTN_SPLITS as u64 * (head_dim as u64 + 2);
        naive.max(split)
    }

    /// Floats of `scores` scratch one [`Self::attention`] call needs on the path it takes
    /// (the query-block prefill kernel needs none).
    pub fn attention_scratch_need(tokens: u32, heads: u32, kv_heads: u32, head_dim: u32, ctx_len: u32, single_seq: bool) -> u64 {
        if head_dim == 128 && single_seq && tokens >= ATTN_PREFILL_MIN {
            0
        } else if head_dim == 128 && heads / kv_heads <= 8 {
            tokens as u64 * heads as u64 * ATTN_SPLITS as u64 * (head_dim as u64 + 2)
        } else {
            tokens as u64 * heads as u64 * ctx_len as u64
        }
    }

    /// Scratch for a session whose calls have at most `max_batch` rows over `n_seq`
    /// sequences, when attention is called either over rows that are each their own
    /// sequence (â‰¤ n_seq rows) or per sequence run (single_seq; split-KV only below
    /// ATTN_PREFILL_MIN rows). With head_dim 128 that is far less than
    /// [`Self::attention_scratch_floats`] of `max_batch` (1.1 GB at 2048 rows for Qwen3).
    pub fn attention_scratch_session(max_batch: u32, n_seq: u32, heads: u32, kv_heads: u32, head_dim: u32, ctx_len: u32) -> u64 {
        if head_dim == 128 && heads / kv_heads <= 8 {
            let rows = max_batch.min(n_seq.max(ATTN_PREFILL_MIN - 1));
            Self::attention_scratch_need(rows, heads, kv_heads, head_dim, ctx_len, false)
        } else {
            Self::attention_scratch_floats(max_batch, heads, head_dim, ctx_len)
        }
    }

    /// Causal GQA attention for `tokens` queries at `positions` (u32 each). Token t attends to
    /// cache rows `kv_base[t] ..= kv_base[t] + positions[t]` (its sequence's region of a
    /// `[rows][kv_heads][head_dim]` cache; single-sequence callers pass zeros). `scores` needs
    /// [`Self::attention_scratch_floats`] floats. head_dim 128: â‰¥ ATTN_PREFILL_MIN tokens use
    /// the query-block kernel when `single_seq` (all rows one sequence: they share K/V tiles;
    /// it uses `kv_base[0]`); fewer use split-KV (any mix of sequences). Else the naive kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: BufferRange,
        k_cache: BufferRange,
        v_cache: BufferRange,
        out: BufferRange,
        scores: BufferRange,
        tokens: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        ctx_len: u32,
        positions: BufferRange,
        kv_base: BufferRange,
        single_seq: bool,
    ) -> Result<()> {
        ensure!(head_dim <= 256, "attention: head_dim {head_dim} > 256");
        ensure!(heads % kv_heads == 0, "attention: heads {heads} not a multiple of kv_heads {kv_heads}");

        let need = Self::attention_scratch_need(tokens, heads, kv_heads, head_dim, ctx_len, single_seq) * 4;
        ensure!(scores.range >= need, "attention: scores scratch {} B < {need} B", scores.range);
        let scale = 1.0 / (head_dim as f32).sqrt();
        if head_dim == 128 && single_seq && tokens >= ATTN_PREFILL_MIN {
            let set = arena.bind(&self.attn_prefill, &[q, k_cache, v_cache, out, positions, kv_base])?;
            return rec.dispatch(
                &self.attn_prefill,
                set,
                [tokens.div_ceil(16), heads, 1],
                &push(&[tokens, heads, kv_heads, scale.to_bits()]),
            );
        }
        if head_dim == 128 && heads / kv_heads <= 8 {
            let set = arena.bind(&self.attn_split, &[q, k_cache, v_cache, scores, positions, kv_base])?;
            rec.dispatch(
                &self.attn_split,
                set,
                [kv_heads, ATTN_SPLITS, tokens],
                &push(&[heads, kv_heads, ATTN_SPLITS, scale.to_bits()]),
            )?;
            rec.barrier();
            let set = arena.bind(&self.attn_merge, &[scores, out])?;
            return rec.dispatch(&self.attn_merge, set, [tokens * heads, 1, 1], &push(&[ATTN_SPLITS]));
        }
        let set = arena.bind(&self.attention, &[q, k_cache, v_cache, out, scores, positions, kv_base])?;
        rec.dispatch(
            &self.attention,
            set,
            [tokens * heads, 1, 1],
            &push(&[heads, kv_heads, head_dim, ctx_len, scale.to_bits()]),
        )
    }

    /// Softmax â†’ top-k â†’ (renormalized) weights per token.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        logits: BufferRange,
        ids: BufferRange,
        weights: BufferRange,
        tokens: u32,
        n_expert: u32,
        k: u32,
        normalize: bool,
    ) -> Result<()> {
        ensure!(n_expert <= ROW_WG, "moe_route: {n_expert} experts > {ROW_WG}");
        ensure!(k <= 64 && k <= n_expert, "moe_route: bad k={k}");
        let set = arena.bind(&self.moe_route, &[logits, ids, weights])?;
        rec.dispatch(&self.moe_route, set, [tokens, 1, 1], &push(&[n_expert, k, normalize as u32]))
    }

    pub fn swiglu(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        gate: BufferRange,
        up: BufferRange,
        out: BufferRange,
        n: u32,
    ) -> Result<()> {
        let set = arena.bind(&self.swiglu, &[gate, up, out])?;
        rec.dispatch(&self.swiglu, set, [ew_groups(n), 1, 1], &push(&[n]))
    }

    /// `x += y` (n floats).
    pub fn add(&self, rec: &mut Recorder, arena: &mut DescriptorArena, x: BufferRange, y: BufferRange, n: u32) -> Result<()> {
        let set = arena.bind(&self.add, &[x, y])?;
        rec.dispatch(&self.add, set, [ew_groups(n), 1, 1], &push(&[n]))
    }

    /// `x[t] += Î£_s weights[t,s] Â· y[tÂ·k + s]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        x: BufferRange,
        y: BufferRange,
        weights: BufferRange,
        tokens: u32,
        dim: u32,
        k: u32,
    ) -> Result<()> {
        let set = arena.bind(&self.moe_combine, &[x, y, weights])?;
        rec.dispatch(&self.moe_combine, set, [dim.div_ceil(EW_WG).max(1), tokens, 1], &push(&[dim, k]))
    }

    /// Store `tokens` rows of K and V (`width` floats each) into the caches at row
    /// `positions[t]` (caller guarantees positions < cache rows).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        k: BufferRange,
        v: BufferRange,
        k_cache: BufferRange,
        v_cache: BufferRange,
        positions: BufferRange,
        kv_base: BufferRange,
        tokens: u32,
        width: u32,
    ) -> Result<()> {
        let set = arena.bind(&self.kv_store, &[k, v, k_cache, v_cache, positions, kv_base])?;
        rec.dispatch(&self.kv_store, set, [width.div_ceil(EW_WG).max(1), tokens, 1], &push(&[width]))
    }

    /// `out[0]` = index of the largest of `x[0..n)` (ties â†’ lowest index).
    pub fn argmax(&self, rec: &mut Recorder, arena: &mut DescriptorArena, x: BufferRange, out: BufferRange, n: u32, rows: u32) -> Result<()> {
        let set = arena.bind(&self.argmax, &[x, out])?;
        rec.dispatch(&self.argmax, set, [1, rows.max(1), 1], &push(&[n]))
    }

    /// Fused attention prologue: per-head RMS norm (weights `qn` / `kn`) + NeoX RoPE on q
    /// (in place) and k, with k and v stored into the caches at row `kv_base[t] + positions[t]`.
    /// Equivalent to rms_norm Ã—2 + rope Ã—2 + kv_store. Needs head_dim â‰¤ 128.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: BufferRange,
        k: BufferRange,
        v: BufferRange,
        qn: BufferRange,
        kn: BufferRange,
        rope: BufferRange,
        positions: BufferRange,
        k_cache: BufferRange,
        v_cache: BufferRange,
        kv_base: BufferRange,
        tokens: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        eps: f32,
    ) -> Result<()> {
        ensure!(head_dim <= 128 && head_dim % 2 == 0, "qk_norm_rope: head_dim {head_dim} unsupported");
        let set = arena.bind(&self.qk_norm_rope, &[q, k, v, qn, kn, rope, positions, k_cache, v_cache, kv_base])?;
        rec.dispatch(
            &self.qk_norm_rope,
            set,
            [tokens * (heads + kv_heads), 1, 1],
            &push(&[heads, kv_heads, head_dim, eps.to_bits()]),
        )
    }

    /// SwiGLU over a fused gate|up output `y = [cols][2n]` â†’ `out = [cols][n]`.
    pub fn swiglu_fused(&self, rec: &mut Recorder, arena: &mut DescriptorArena, y: BufferRange, out: BufferRange, n: u32, cols: u32) -> Result<()> {
        let set = arena.bind(&self.swiglu_fused, &[y, out])?;
        rec.dispatch(&self.swiglu_fused, set, [ew_groups(n * cols), 1, 1], &push(&[n, cols]))
    }

    /// Prefill GEMM over quantized weights: `c[r] (+)= W Â· a[r / x_div]` for rows `r < m`.
    /// With `groups = Some((grp, E))` (from [`Self::moe_group`]) it runs per expert over the
    /// slots listed for that expert instead (`m` = total slots; the grid covers the tile list).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_q(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        a: BufferRange,
        c: BufferRange,
        groups: Option<(BufferRange, u32)>,
        m: u32,
        n: u32,
        k: u32,
        x_div: u32,
        accumulate: bool,
    ) -> Result<()> {
        self.gemm_q_mapped(rec, arena, q, w, a, c, groups, None, m, n, k, x_div, accumulate)
    }

    /// [`Self::gemm_q`] with M13 expert residency (grouped only): tiles whose expert is not
    /// in `emap.pass` exit; the others read `w` at the mapped index.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_q_mapped(
        &self,
        rec: &mut Recorder,
        arena: &mut DescriptorArena,
        q: QType,
        w: BufferRange,
        a: BufferRange,
        c: BufferRange,
        groups: Option<(BufferRange, u32)>,
        emap: Option<EMap>,
        m: u32,
        n: u32,
        k: u32,
        x_div: u32,
        accumulate: bool,
    ) -> Result<()> {
        ensure!(k as usize % QK == 0, "gemm_q: K={k} must be a multiple of {QK}");
        ensure!(emap.is_none() || groups.is_some(), "gemm_q: an expert map needs grouped slots");
        let (p, cfg) = match (&self.gemm_cm, groups) {
            (Some(cm), None) => (&cm[qi(q)][0], GEMM_CM),
            (Some(cm), Some(_)) => (&cm[qi(q)][1], GEMM_CM_GROUPED),
            (None, None) => (&self.gemm_q[qi(q)][0], GEMM_Q_DENSE),
            (None, Some(_)) => (&self.gemm_q[qi(q)][1], GEMM_Q_GROUPED),
        };
        let (g, experts) = groups.unwrap_or((w, 0));
        // Dense tensor-core GEMMs with few workgroups split K (small m: batched decode).
        let ks = if groups.is_none() && self.gemm_cm.is_some() { self.ksplit(m, n, k, cfg) } else { 1 };
        let p = match (&self.gemm_cm, ks > 1) {
            (Some(cm), true) => &cm[qi(q)][2],
            _ => p,
        };
        let part = match (&self.splitk_buf, ks > 1) {
            (Some(b), true) => b.whole(),
            _ => w,
        };
        let set = arena.bind(p, &[w, a, c, g, emap.map_or(w, |e| e.map), part])?;
        let grid = match groups {
            None => [n.div_ceil(cfg.bn), m.div_ceil(cfg.bm), ks],
            Some(_) => [n.div_ceil(cfg.bn), moe_tile_cap(m, experts, self.grouped_bm()), 1],
        };
        let pass = emap.map_or(0, |e| e.pass as u32);
        if ks == 1 {
            return rec.dispatch(p, set, grid, &push(&[m, n, k, x_div, experts, accumulate as u32, pass, 1]));
        }
        // Partials → barrier → reduce into C → barrier: the scratch is shared by every
        // split GEMM, and callers record independent GEMMs (q, k, v) without barriers, so
        // the trailing barrier keeps the next split GEMM off the partials being reduced.
        rec.dispatch(p, set, grid, &push(&[m, n, k, x_div, experts, 0, pass, ks]))?;
        rec.barrier();
        let mn = m * n;
        let set = arena.bind(&self.splitk_reduce, &[part, c])?;
        rec.dispatch(&self.splitk_reduce, set, [ew_groups(mn), 1, 1], &push(&[mn, ks, accumulate as u32]))?;
        rec.barrier();
        Ok(())
    }

    /// Rows per grouped-GEMM tile (the tile list from moe_group must match the GEMM used).
    fn grouped_bm(&self) -> u32 {
        if self.gemm_cm.is_some() { GEMM_CM_GROUPED.bm } else { GEMM_Q_GROUPED.bm }
    }

    /// Switch the KV-cache kernels (KV store, fused QK-norm/RoPE/store, every attention) to
    /// an **f16** cache: callers then size KV buffers at 2 bytes per element
    /// ([`Self::kv_bytes`]). Values are rounded to f16 when stored; all math stays f32.
    pub fn enable_kv_f16(&mut self) -> Result<()> {
        let ctx = self.ctx;
        ensure!(ctx.storage_f16, "f16 KV cache needs storageBuffer16BitAccess + shaderFloat16");
        self.attention = pipeline(ctx, "attention_f16", 7, 20, &[(0, ROW_WG)], true, ROW_WG)?;
        self.attn_split = pipeline(ctx, "attn_split_f16", 6, 16, &[], true, 128)?;
        self.attn_prefill = attn_prefill_pipeline(ctx, "attn_prefill_f16")?;
        self.kv_store = pipeline(ctx, "kv_store_f16", 6, 4, &[(0, EW_WG)], false, EW_WG)?;
        self.qk_norm_rope = pipeline(ctx, "qk_norm_rope_f16", 10, 16, &[], true, 64)?;
        self.kv_f16 = true;
        Ok(())
    }

    /// Bytes per KV-cache element (4, or 2 after [`Self::enable_kv_f16`]).
    pub fn kv_bytes(&self) -> u64 {
        if self.kv_f16 { 2 } else { 4 }
    }

    /// Use the scalar FP32 prefill GEMM even on tensor-core devices (tests, A/B).
    pub fn disable_coopmat(&mut self) {
        self.gemm_cm = None;
    }

    /// Whether prefill GEMMs run on tensor cores (cooperative matrix).
    pub fn uses_coopmat(&self) -> bool {
        self.gemm_cm.is_some()
    }

    /// Group `slots` MoE slots by expert: `grp` (sized by [`moe_group_words`]) = counts[E] |
    /// offsets[E] | slot ids[slots] | grouped-GEMM tile list.
    pub fn moe_group(&self, rec: &mut Recorder, arena: &mut DescriptorArena, ids: BufferRange, grp: BufferRange, slots: u32, n_expert: u32) -> Result<()> {
        ensure!(n_expert <= 256, "moe_group: at most 256 experts");
        self.moe_group_bm(rec, arena, ids, grp, slots, n_expert, self.grouped_bm())
    }

    /// [`Self::moe_group`] with tiles of [`GEMV_NCOL`] slots, for [`Self::gemv_grouped`].
    pub fn moe_group_gemv(&self, rec: &mut Recorder, arena: &mut DescriptorArena, ids: BufferRange, grp: BufferRange, slots: u32, n_expert: u32) -> Result<()> {
        self.moe_group_bm(rec, arena, ids, grp, slots, n_expert, GEMV_NCOL)
    }

    /// [`Self::moe_group`] with tiles of [`DOT_NCOL`] slots, for [`Self::gemv_dot_grouped`].
    pub fn moe_group_dot(&self, rec: &mut Recorder, arena: &mut DescriptorArena, ids: BufferRange, grp: BufferRange, slots: u32, n_expert: u32) -> Result<()> {
        self.moe_group_bm(rec, arena, ids, grp, slots, n_expert, DOT_NCOL)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_group_bm(&self, rec: &mut Recorder, arena: &mut DescriptorArena, ids: BufferRange, grp: BufferRange, slots: u32, n_expert: u32, bm: u32) -> Result<()> {
        ensure!(n_expert <= 256, "moe_group: at most 256 experts");
        let set = arena.bind(&self.moe_group, &[ids, grp])?;
        rec.dispatch(&self.moe_group, set, [1, 1, 1], &push(&[slots, n_expert, bm, moe_tile_cap(slots, n_expert, bm)]))
    }

    pub fn ctx(&self) -> &'a DeviceContext {
        self.ctx
    }
}

/// cos/sin table for NeoX RoPE: `[pos][head_dim/2]` of (cos, sin), computed in f64 as
/// theta = pos Â· base^(-2i/head_dim).
pub fn rope_table(ctx_len: u32, head_dim: u32, base: f64) -> Vec<[f32; 2]> {
    let half = head_dim as usize / 2;
    let mut t = Vec::with_capacity(ctx_len as usize * half);
    for p in 0..ctx_len as usize {
        for i in 0..half {
            let theta = p as f64 * base.powf(-2.0 * i as f64 / head_dim as f64);
            t.push([theta.cos() as f32, theta.sin() as f32]);
        }
    }
    t
}

/// Tile-list capacity for grouped GEMM over `slots` slots: every expert's last tile may be
/// partial, so at most ceil(slots / BM) + E tiles.
fn moe_tile_cap(slots: u32, n_expert: u32, bm: u32) -> u32 {
    slots.div_ceil(bm) + n_expert
}

/// Bytes of [`Ops::quant_q8`]'s int8 planes (q and residual) for `rows` rows of `k`.
pub fn q8_bytes(rows: u32, k: u32) -> u64 {
    2 * rows as u64 * k as u64
}

/// Bytes of [`Ops::quant_q8`]'s (scale, Σx) pairs for `rows` rows of `k`.
pub fn q8_scale_bytes(rows: u32, k: u32) -> u64 {
    rows as u64 * (k as u64 / 32) * 8
}

/// u32 words of the [`Ops::moe_group`] output buffer.
pub fn moe_group_words(slots: u32, n_expert: u32) -> u64 {
    // Sized for the smallest tile height (the grouped GEMVs), which needs the most.
    let bm = GEMM_Q_GROUPED.bm.min(GEMM_CM_GROUPED.bm).min(GEMV_NCOL).min(DOT_NCOL);
    2 * n_expert as u64 + slots as u64 + moe_tile_cap(slots, n_expert, bm) as u64
}
