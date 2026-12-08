//! M6 op tests: every op against a CPU reference. Skips without a Vulkan 1.3 device.
//! Run with `--release` (the references are slow in debug).

use anyhow::Result;
use mafic_kernels::ops::{moe_group_words, rope_table, EMap, EPass, GemvConfigs, Ops, XIn, EMAP_COLD};
use mafic_kernels::quant::{dequantize, f16_to_f32, f32_to_f16, random_weights, QType, QK};
use mafic_kernels::reference::test_values;
use mafic_kernels::GemvConfig;
use mafic_runtime::{AsRange, DescriptorArena, DeviceBuffer, DeviceContext, Recorder, Submitter};

struct Env {
    ctx: DeviceContext,
}

fn env() -> Option<Env> {
    match DeviceContext::bootstrap() {
        Ok(ctx) => Some(Env { ctx }),
        Err(e) => {
            eprintln!("skipping: no usable Vulkan device ({e:#})");
            None
        }
    }
}

fn upload<'a>(ctx: &'a DeviceContext, sub: &Submitter, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let b = DeviceBuffer::new(ctx, (bytes.len() as u64).max(4).next_multiple_of(4))?;
    sub.upload(&b, bytes)?;
    Ok(b)
}

fn upload_f32<'a>(ctx: &'a DeviceContext, sub: &Submitter, v: &[f32]) -> Result<DeviceBuffer<'a>> {
    upload(ctx, sub, bytemuck::cast_slice(v))
}

fn upload_u32<'a>(ctx: &'a DeviceContext, sub: &Submitter, v: &[u32]) -> Result<DeviceBuffer<'a>> {
    upload(ctx, sub, bytemuck::cast_slice(v))
}

fn zeros<'a>(ctx: &'a DeviceContext, sub: &Submitter, floats: usize) -> Result<DeviceBuffer<'a>> {
    upload_f32(ctx, sub, &vec![f32::NAN; floats])
}

fn read_f32(sub: &Submitter, b: &DeviceBuffer) -> Vec<f32> {
    bytemuck::cast_slice(&sub.download(b).unwrap()).to_vec()
}

fn read_u32(sub: &Submitter, b: &DeviceBuffer) -> Vec<u32> {
    bytemuck::cast_slice(&sub.download(b).unwrap()).to_vec()
}

/// Record and run one batch of ops.
fn run(ctx: &DeviceContext, f: impl FnOnce(&mut Recorder, &mut DescriptorArena) -> Result<()>) {
    let mut rec = Recorder::new(ctx).unwrap();
    let mut arena = DescriptorArena::new(ctx);
    rec.begin().unwrap();
    f(&mut rec, &mut arena).unwrap();
    rec.submit_wait().unwrap();
}

fn assert_close(got: &[f32], want: &[f64], rel: f64, abs: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = abs + rel * w.abs();
        assert!(
            g.is_finite() && (g as f64 - w).abs() <= tol,
            "{what}[{i}]: gpu {g} vs cpu {w} (tol {tol})"
        );
    }
}

const QTYPES: [QType; 3] = [QType::F32, QType::Q4K, QType::Q6K];

#[test]
fn gemv_dense_batched_and_moe() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    for cfgs in [GemvConfigs::default(), {
        let c = GemvConfig { wg_size: 256, rows: 3 };
        GemvConfigs { f32: c, q4k: c, q6k: c }
    }] {
        let ops = Ops::new(&ctx, cfgs).unwrap();
        for q in QTYPES {
            let (experts, n, k) = (3usize, 300usize, 768usize);
            let wb = random_weights(q, experts * n, k, 5);
            let wf = dequantize(q, &wb);
            let columns = 4usize;
            let x = test_values(columns * k, 9);
            let w = upload(&ctx, &sub, &wb).unwrap();
            let xb = upload_f32(&ctx, &sub, &x).unwrap();

            // Dense batched: columns use expert 0, each its own x row.
            let y = zeros(&ctx, &sub, columns * n).unwrap();
            run(&ctx, |rec, ar| {
                ops.gemv(rec, ar, q, w.whole(), xb.whole(), y.whole(), None, n as u32, k as u32, columns as u32, 1)
            });
            let want: Vec<f64> = (0..columns)
                .flat_map(|c| {
                    let (wf, x) = (&wf, &x);
                    (0..n).map(move |r| (0..k).map(|i| wf[r * k + i] as f64 * x[c * k + i] as f64).sum())
                })
                .collect();
            assert_close(&read_f32(&sub, &y), &want, 1e-4, 1e-4, &format!("gemv {} dense {cfgs:?}", q.label()));

            // MoE: 4 slots of one token share x row 0 (x_div = 4), experts [2, 0, 1, 2].
            let ids = [2u32, 0, 1, 2];
            let idb = upload_u32(&ctx, &sub, &ids).unwrap();
            let y = zeros(&ctx, &sub, 4 * n).unwrap();
            run(&ctx, |rec, ar| {
                ops.gemv(rec, ar, q, w.whole(), xb.whole(), y.whole(), Some(idb.whole()), n as u32, k as u32, 4, 4)
            });
            let want: Vec<f64> = ids
                .iter()
                .flat_map(|&e| {
                    let (wf, x) = (&wf, &x);
                    (0..n).map(move |r| (0..k).map(|i| wf[(e as usize * n + r) * k + i] as f64 * x[i] as f64).sum())
                })
                .collect();
            assert_close(&read_f32(&sub, &y), &want, 1e-4, 1e-4, &format!("gemv {} moe", q.label()));
        }
    }
}

#[test]
fn get_rows_and_dequant() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    for q in QTYPES {
        let (rows, k) = (50usize, 512usize);
        let wb = random_weights(q, rows, k, 3);
        let wf = dequantize(q, &wb);
        let w = upload(&ctx, &sub, &wb).unwrap();
        let ids = [7u32, 0, 49, 7];
        let idb = upload_u32(&ctx, &sub, &ids).unwrap();
        let out = zeros(&ctx, &sub, ids.len() * k).unwrap();
        run(&ctx, |rec, ar| ops.get_rows(rec, ar, q, w.whole(), idb.whole(), out.whole(), k as u32, ids.len() as u32));
        let want: Vec<f64> = ids
            .iter()
            .flat_map(|&r| wf[r as usize * k..(r as usize + 1) * k].iter().map(|&v| v as f64))
            .collect();
        assert_close(&read_f32(&sub, &out), &want, 0.0, 1e-6, &format!("get_rows {}", q.label()));

        if q != QType::F32 {
            let blocks = (rows * k / QK) as u32;
            let outh = upload(&ctx, &sub, &vec![0xFFu8; rows * k * 2]).unwrap();
            run(&ctx, |rec, ar| ops.dequant_f16(rec, ar, q, w.whole(), outh.whole(), blocks));
            // The shader rounds to nearest even itself (f16_round.glsl: AMD's packHalf2x16
            // truncates), but its f32 decode can differ from the CPU's in the last bit, which
            // flips a near-tie: allow one f16 ulp.
            let got = bytemuck::cast_slice::<u8, u16>(&sub.download(&outh).unwrap()).to_vec();
            assert_eq!(got.len(), wf.len(), "dequant_f16 {}: length", q.label());
            for (i, (&g, &v)) in got.iter().zip(&wf).enumerate() {
                let w = f32_to_f16(v);
                // Same sign, magnitude bits at most one apart (±0 compare equal).
                let ulps = if (g | w) & 0x7FFF == 0 { 0 } else if (g ^ w) & 0x8000 != 0 { u16::MAX } else { g.abs_diff(w) };
                assert!(
                    f16_to_f32(g).is_finite() && ulps <= 1,
                    "dequant_f16 {}[{i}]: gpu {} vs cpu {} ({ulps} f16 ulps)",
                    q.label(),
                    f16_to_f32(g),
                    f16_to_f32(w)
                );
            }
        }
    }
}

#[test]
fn rms_norm_model_and_qk() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    for (rows, width) in [(5usize, 2048usize), (64, 128)] {
        let x = test_values(rows * width, 1);
        let w = test_values(width, 2);
        let xb = upload_f32(&ctx, &sub, &x).unwrap();
        let wb = upload_f32(&ctx, &sub, &w).unwrap();
        // In place, as the executor uses it.
        run(&ctx, |rec, ar| ops.rms_norm(rec, ar, xb.whole(), wb.whole(), xb.whole(), rows as u32, width as u32, 1e-6));
        let want: Vec<f64> = (0..rows)
            .flat_map(|r| {
                let row = &x[r * width..(r + 1) * width];
                let ms = row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / width as f64;
                let s = 1.0 / (ms + 1e-6).sqrt();
                let w = &w;
                row.iter().enumerate().map(move |(i, &v)| v as f64 * s * w[i] as f64).collect::<Vec<_>>()
            })
            .collect();
        assert_close(&read_f32(&sub, &xb), &want, 1e-5, 1e-6, &format!("rms_norm {rows}x{width}"));
    }
}

#[test]
fn rope_neox() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    let (heads, hd, ctx_len) = (4usize, 128usize, 2048u32);
    let pos = [0u32, 7, 2000];
    let x = test_values(pos.len() * heads * hd, 4);
    let table = rope_table(ctx_len, hd as u32, 1e7);
    let xb = upload_f32(&ctx, &sub, &x).unwrap();
    let pb = upload_u32(&ctx, &sub, &pos).unwrap();
    let tb = upload(&ctx, &sub, bytemuck::cast_slice(&table)).unwrap();
    run(&ctx, |rec, ar| ops.rope(rec, ar, xb.whole(), pb.whole(), tb.whole(), pos.len() as u32, heads as u32, hd as u32));
    let mut want = vec![0f64; x.len()];
    for (t, &p) in pos.iter().enumerate() {
        for h in 0..heads {
            let base = (t * heads + h) * hd;
            for i in 0..hd / 2 {
                let theta = p as f64 * 1e7f64.powf(-2.0 * i as f64 / hd as f64);
                let (a, b) = (x[base + i] as f64, x[base + i + hd / 2] as f64);
                want[base + i] = a * theta.cos() - b * theta.sin();
                want[base + i + hd / 2] = a * theta.sin() + b * theta.cos();
            }
        }
    }
    assert_close(&read_f32(&sub, &xb), &want, 1e-6, 1e-6, "rope");
}

#[test]
fn attention_causal_gqa() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    // (heads, kv_heads, head_dim, positions): split-KV path with G = 4 and G = 8 (incl.
    // position 0 → one valid row, most splits empty), and the naive fallback (head_dim 64).
    // ≥ 16 tokens take the query-block prefill kernel: 40 tokens (partial last block) at
    // 100..140 with G = 8, and 20 tokens from position 0 with G = 4.
    let prefill_a: Vec<u32> = (100..140).collect();
    let prefill_b: Vec<u32> = (0..20).collect();
    // Multi-sequence (batched decode): 3 rows in 3 sequences of a 300-row-per-sequence cache
    // (bases 0, 300, 600), through split-KV and through the naive kernel.
    let z3 = [0u32; 3];
    let z40 = [0u32; 40];
    let z20 = [0u32; 20];
    let multi = [0u32, 300, 600];
    let cases: [(usize, usize, usize, &[u32], &[u32]); 7] = [
        (8, 2, 128, &[200, 201, 202], &z3),
        (32, 4, 128, &[0, 37, 299], &z3),
        (8, 2, 64, &[200, 201, 202], &z3),
        (32, 4, 128, &prefill_a, &z40),
        (8, 2, 128, &prefill_b, &z20),
        (32, 4, 128, &[10, 200, 37], &multi),
        (8, 2, 64, &[10, 200, 37], &multi),
    ];
    for (h, hkv, d, positions, bases) in cases {
        attention_case(&ctx, &sub, &ops, h, hkv, d, positions, bases, false);
    }
    // The same cases over an f16 cache (M13): the reference uses the f16-rounded K/V.
    let mut ops16 = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    if ops16.enable_kv_f16().is_err() {
        return;
    }
    for (h, hkv, d, positions, bases) in cases {
        attention_case(&ctx, &sub, &ops16, h, hkv, d, positions, bases, true);
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_case(ctx: &DeviceContext, sub: &Submitter, ops: &Ops, h: usize, hkv: usize, d: usize, positions: &[u32], bases: &[u32], f16: bool) {
    let (t, ctx_len) = (positions.len(), 300usize);
    let rows = ctx_len * 3; // room for 3 sequences
    let q = test_values(t * h * d, 11);
    let r16 = |v: f32| if f16 { f16_to_f32(f32_to_f16(v)) } else { v };
    let kc: Vec<f32> = test_values(rows * hkv * d, 12).into_iter().map(r16).collect();
    let vc: Vec<f32> = test_values(rows * hkv * d, 13).into_iter().map(r16).collect();
    let qb = upload_f32(ctx, sub, &q).unwrap();
    let kv_up = |v: &[f32]| if f16 { upload(ctx, sub, bytemuck::cast_slice(&v.iter().map(|&x| f32_to_f16(x)).collect::<Vec<u16>>())).unwrap() } else { upload_f32(ctx, sub, v).unwrap() };
    let kb = kv_up(&kc);
    let vb = kv_up(&vc);
    let out = zeros(ctx, sub, t * h * d).unwrap();
    let scratch = Ops::attention_scratch_floats(t as u32, h as u32, d as u32, ctx_len as u32);
    let scores = zeros(ctx, sub, scratch as usize).unwrap();
    let pb = upload_u32(ctx, sub, positions).unwrap();
    let bb = upload_u32(ctx, sub, bases).unwrap();
    let single = bases.iter().all(|&b| b == bases[0]);
    run(ctx, |rec, ar| {
        ops.attention(
            rec, ar, qb.whole(), kb.whole(), vb.whole(), out.whole(), scores.whole(),
            t as u32, h as u32, hkv as u32, d as u32, ctx_len as u32, pb.whole(), bb.whole(), single,
        )
    });
    let scale = 1.0 / (d as f64).sqrt();
    let mut want = vec![0f64; t * h * d];
    for ti in 0..t {
        let n_kv = positions[ti] as usize + 1;
        let base = bases[ti] as usize;
        for hi in 0..h {
            let g = hi / (h / hkv);
            let qrow = &q[(ti * h + hi) * d..][..d];
            let s: Vec<f64> = (0..n_kv)
                .map(|j| {
                    let krow = &kc[((base + j) * hkv + g) * d..][..d];
                    qrow.iter().zip(krow).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale
                })
                .collect();
            let m = s.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = s.iter().map(|&v| (v - m).exp()).collect();
            let l: f64 = e.iter().sum();
            for di in 0..d {
                want[(ti * h + hi) * d + di] =
                    (0..n_kv).map(|j| e[j] * vc[((base + j) * hkv + g) * d + di] as f64).sum::<f64>() / l;
            }
        }
    }
    assert_close(&read_f32(sub, &out), &want, 1e-4, 1e-5, &format!("attention h={h} hkv={hkv} d={d} f16={f16}"));
}

#[test]
fn moe_route_topk() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    let (t, e, k) = (5usize, 128usize, 8usize);
    // Distinct logits per token.
    let logits: Vec<f32> = (0..t * e)
        .map(|i| (((i as u32).wrapping_mul(2_654_435_761) >> 12) % 100_000) as f32 / 10_000.0 - 5.0)
        .collect();
    let lb = upload_f32(&ctx, &sub, &logits).unwrap();
    let ids = upload_u32(&ctx, &sub, &vec![u32::MAX; t * k]).unwrap();
    let wts = zeros(&ctx, &sub, t * k).unwrap();
    run(&ctx, |rec, ar| ops.moe_route(rec, ar, lb.whole(), ids.whole(), wts.whole(), t as u32, e as u32, k as u32, true));
    let (gi, gw) = (read_u32(&sub, &ids), read_f32(&sub, &wts));
    for ti in 0..t {
        let row = &logits[ti * e..(ti + 1) * e];
        let m = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
        let p: Vec<f64> = row.iter().map(|&v| (v as f64 - m).exp()).collect();
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
        let top = &order[..k];
        let total: f64 = top.iter().map(|&i| p[i]).sum();
        for s in 0..k {
            assert_eq!(gi[ti * k + s] as usize, top[s], "token {ti} slot {s}");
            let want = p[top[s]] / total;
            assert!((gw[ti * k + s] as f64 - want).abs() < 1e-5, "token {ti} slot {s} weight");
        }
    }
}

#[test]
fn swiglu_add_combine() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    let n = 10_000usize;
    let g = test_values(n, 21);
    let u = test_values(n, 22);
    let gb = upload_f32(&ctx, &sub, &g).unwrap();
    let ub = upload_f32(&ctx, &sub, &u).unwrap();
    let ob = zeros(&ctx, &sub, n).unwrap();
    run(&ctx, |rec, ar| {
        ops.swiglu(rec, ar, gb.whole(), ub.whole(), ob.whole(), n as u32)?;
        rec.barrier();
        ops.add(rec, ar, ob.whole(), gb.whole(), n as u32)
    });
    let want: Vec<f64> = (0..n)
        .map(|i| {
            let gv = g[i] as f64;
            gv / (1.0 + (-gv).exp()) * u[i] as f64 + gv
        })
        .collect();
    assert_close(&read_f32(&sub, &ob), &want, 1e-5, 1e-6, "swiglu+add");

    let (t, dim, k) = (3usize, 2048usize, 8usize);
    let x = test_values(t * dim, 31);
    let y = test_values(t * k * dim, 32);
    let w = test_values(t * k, 33);
    let xb = upload_f32(&ctx, &sub, &x).unwrap();
    let yb = upload_f32(&ctx, &sub, &y).unwrap();
    let wb = upload_f32(&ctx, &sub, &w).unwrap();
    run(&ctx, |rec, ar| ops.moe_combine(rec, ar, xb.whole(), yb.whole(), wb.whole(), t as u32, dim as u32, k as u32));
    let want: Vec<f64> = (0..t * dim)
        .map(|idx| {
            let (ti, i) = (idx / dim, idx % dim);
            x[idx] as f64 + (0..k).map(|s| w[ti * k + s] as f64 * y[(ti * k + s) * dim + i] as f64).sum::<f64>()
        })
        .collect();
    assert_close(&read_f32(&sub, &xb), &want, 1e-5, 1e-6, "moe_combine");
}

#[test]
fn kv_store_scatter() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    let (t, width, rows) = (3usize, 1024usize, 20usize);
    let k = test_values(t * width, 21);
    let v = test_values(t * width, 22);
    let positions = [7u32, 2, 9];
    let bases = [0u32, 10, 0]; // row 1 belongs to a second sequence at cache row 10
    let (kb, vb) = (upload_f32(&ctx, &sub, &k).unwrap(), upload_f32(&ctx, &sub, &v).unwrap());
    let pb = upload_u32(&ctx, &sub, &positions).unwrap();
    let bb = upload_u32(&ctx, &sub, &bases).unwrap();
    let kc = upload_f32(&ctx, &sub, &vec![0.0; rows * width]).unwrap();
    let vc = upload_f32(&ctx, &sub, &vec![0.0; rows * width]).unwrap();
    run(&ctx, |rec, ar| {
        ops.kv_store(rec, ar, kb.whole(), vb.whole(), kc.whole(), vc.whole(), pb.whole(), bb.whole(), t as u32, width as u32)
    });
    let (gk, gv) = (read_f32(&sub, &kc), read_f32(&sub, &vc));
    for (src, got) in [(&k, &gk), (&v, &gv)] {
        let mut want = vec![0f64; rows * width];
        for (ti, &p) in positions.iter().enumerate() {
            for i in 0..width {
                want[(bases[ti] + p) as usize * width + i] = src[ti * width + i] as f64;
            }
        }
        assert_close(got, &want, 0.0, 0.0, "kv_store");
    }
}

#[test]
fn argmax_ties_lowest() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    let n = 151_936usize;
    let mut x = test_values(n, 31);
    for (i, want) in [(100_000usize, 100_000u32), (5, 5)] {
        // Plant the maximum at `i` and again at a higher index: the lower one must win.
        x[i] = 50.0;
        x[n - 1] = 50.0;
        let xb = upload_f32(&ctx, &sub, &x).unwrap();
        let out = upload_u32(&ctx, &sub, &[u32::MAX]).unwrap();
        run(&ctx, |rec, ar| ops.argmax(rec, ar, xb.whole(), out.whole(), n as u32, 1));
        assert_eq!(read_u32(&sub, &out)[0], want);
    }
    // Per-row argmax (batched decode): 3 rows with maxima planted at different indices.
    let rows = 3usize;
    let mut xs = test_values(rows * n, 32);
    let wants = [17u32, 151_000, 4096];
    for (r, &w) in wants.iter().enumerate() {
        xs[r * n + w as usize] = 60.0;
    }
    let xb = upload_f32(&ctx, &sub, &xs).unwrap();
    let out = upload_u32(&ctx, &sub, &[u32::MAX; 3]).unwrap();
    run(&ctx, |rec, ar| ops.argmax(rec, ar, xb.whole(), out.whole(), n as u32, rows as u32));
    assert_eq!(read_u32(&sub, &out), wants.to_vec());
}

#[test]
fn gemv_fused_inputs() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    let silu = |g: f64| g / (1.0 + (-g).exp());
    for q in QTYPES {
        for k in [768usize, 2048, 4352] {
            let (experts, n, eps) = (3usize, 300usize, 1e-6f32);
            let wb = random_weights(q, experts * n, k, 7);
            let wf = dequantize(q, &wb);
            let w = upload(&ctx, &sub, &wb).unwrap();
            let dot = |e: usize, r: usize, x: &[f64]| -> f64 {
                (0..k).map(|i| wf[(e * n + r) * k + i] as f64 * x[i]).sum()
            };

            // RMS norm fused + accumulate: y += W · rmsnorm(x) · g, 2 dense columns.
            let x = test_values(2 * k, 3);
            let g = test_values(k, 4);
            let y0 = test_values(2 * n, 5);
            let (xb, gb) = (upload_f32(&ctx, &sub, &x).unwrap(), upload_f32(&ctx, &sub, &g).unwrap());
            let y = upload_f32(&ctx, &sub, &y0).unwrap();
            let xin = XIn::RmsNorm { weight: gb.whole(), eps };
            run(&ctx, |rec, ar| {
                ops.gemv_ex(rec, ar, q, w.whole(), xb.whole(), xin, y.whole(), None, n as u32, k as u32, 2, 1, true)
            });
            let mut want = Vec::new();
            for col in 0..2 {
                let row = &x[col * k..(col + 1) * k];
                let ms = row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / k as f64;
                let r = 1.0 / (ms + eps as f64).sqrt();
                let xn: Vec<f64> = row.iter().zip(&g).map(|(&a, &b)| a as f64 * r * b as f64).collect();
                want.extend((0..n).map(|rw| y0[col * n + rw] as f64 + dot(0, rw, &xn)));
            }
            assert_close(&read_f32(&sub, &y), &want, 1e-4, 1e-4, &format!("gemv rmsnorm+acc {} k={k}", q.label()));

            // SwiGLU fused: 3 slots, x rows are [gate | up] (2k), experts [2, 0, 1].
            let ids = [2u32, 0, 1];
            let gu = test_values(3 * 2 * k, 6);
            let (gub, idb) = (upload_f32(&ctx, &sub, &gu).unwrap(), upload_u32(&ctx, &sub, &ids).unwrap());
            let y = zeros(&ctx, &sub, 3 * n).unwrap();
            run(&ctx, |rec, ar| {
                ops.gemv_ex(rec, ar, q, w.whole(), gub.whole(), XIn::SwiGlu, y.whole(), Some(idb.whole()), n as u32, k as u32, 3, 1, false)
            });
            let mut want = Vec::new();
            for (s, &e) in ids.iter().enumerate() {
                let row = &gu[s * 2 * k..(s + 1) * 2 * k];
                let a: Vec<f64> = (0..k).map(|i| silu(row[i] as f64) * row[k + i] as f64).collect();
                want.extend((0..n).map(|rw| dot(e as usize, rw, &a)));
            }
            assert_close(&read_f32(&sub, &y), &want, 1e-4, 1e-4, &format!("gemv swiglu {} k={k}", q.label()));
        }
    }
}

#[test]
fn gemm_q_dense_and_grouped() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    // Tensor-core path (if the device has it), then the scalar path. The tensor-core GEMM
    // rounds A and the dequantized W to f16, so its reference does too, and its f32
    // accumulation does not round exactly like a CPU sum (looser tolerance).
    let r16 = |v: f32| f16_to_f32(f32_to_f16(v));
    for scalar in [false, true] {
    let mut ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    if scalar {
        ops.disable_coopmat();
    } else if !ops.uses_coopmat() {
        continue;
    }
    let f16_in = ops.uses_coopmat();
    let tol = if f16_in { (2e-3, 3e-4) } else { (1e-4, 1e-4) };
    for q in QTYPES {
        for k in [768usize, 2048] {
            let (experts, n) = (5usize, 200usize);
            let wb = random_weights(q, experts * n, k, 17);
            let wf: Vec<f32> = dequantize(q, &wb).into_iter().map(|v| if f16_in { r16(v) } else { v }).collect();
            let w = upload(&ctx, &sub, &wb).unwrap();
            let dot = |e: usize, r: usize, x: &[f32]| -> f64 {
                (0..k).map(|i| wf[(e * n + r) * k + i] as f64 * if f16_in { r16(x[i]) } else { x[i] } as f64).sum()
            };

            // Dense, 70 rows (ragged vs the 64-row tile), accumulate onto c0.
            let m = 70usize;
            let a = test_values(m * k, 18);
            let c0 = test_values(m * n, 19);
            let (ab, cb) = (upload_f32(&ctx, &sub, &a).unwrap(), upload_f32(&ctx, &sub, &c0).unwrap());
            run(&ctx, |rec, ar| {
                ops.gemm_q(rec, ar, q, w.whole(), ab.whole(), cb.whole(), None, m as u32, n as u32, k as u32, 1, true)
            });
            let want: Vec<f64> =
                (0..m).flat_map(|r| (0..n).map(move |j| (r, j))).map(|(r, j)| c0[r * n + j] as f64 + dot(0, j, &a[r * k..(r + 1) * k])).collect();
            assert_close(&read_f32(&sub, &cb), &want, tol.0, tol.1, &format!("gemm_q dense {} k={k} f16={f16_in}", q.label()));

            // Dense, 8 rows (batched decode; on tensor cores this splits K), overwriting C.
            let m8 = 8usize;
            let c8 = upload_f32(&ctx, &sub, &test_values(m8 * n, 21)).unwrap();
            run(&ctx, |rec, ar| {
                ops.gemm_q(rec, ar, q, w.whole(), ab.whole(), c8.whole(), None, m8 as u32, n as u32, k as u32, 1, false)
            });
            let want: Vec<f64> =
                (0..m8).flat_map(|r| (0..n).map(move |j| (r, j))).map(|(r, j)| dot(0, j, &a[r * k..(r + 1) * k])).collect();
            assert_close(&read_f32(&sub, &c8), &want, tol.0, tol.1, &format!("gemm_q dense m=8 {} k={k} f16={f16_in}", q.label()));

            // Grouped: 40 tokens × top-2 = 80 slots over 5 experts; A rows are tokens (x_div 2).
            let (tokens, top) = (40usize, 2usize);
            let slots = tokens * top;
            let ids: Vec<u32> = (0..slots).map(|s| ((s * 7 + s / 3) % experts) as u32).collect();
            let idb = upload_u32(&ctx, &sub, &ids).unwrap();
            let grp = upload_u32(&ctx, &sub, &vec![u32::MAX; moe_group_words(slots as u32, experts as u32) as usize]).unwrap();
            let yb = zeros(&ctx, &sub, slots * n).unwrap();
            run(&ctx, |rec, ar| {
                ops.moe_group(rec, ar, idb.whole(), grp.whole(), slots as u32, experts as u32)?;
                rec.barrier();
                ops.gemm_q(rec, ar, q, w.whole(), ab.whole(), yb.whole(), Some((grp.whole(), experts as u32)), slots as u32, n as u32, k as u32, top as u32, false)
            });
            let want: Vec<f64> = (0..slots)
                .flat_map(|s| (0..n).map(move |j| (s, j)))
                .map(|(s, j)| dot(ids[s] as usize, j, &a[(s / top) * k..(s / top + 1) * k]))
                .collect();
            assert_close(&read_f32(&sub, &yb), &want, tol.0, tol.1, &format!("gemm_q grouped {} k={k} f16={f16_in}", q.label()));

            // The grouping itself: counts, exclusive offsets, every slot listed under its expert.
            let g = read_u32(&sub, &grp);
            let mut seen = vec![false; slots];
            for e in 0..experts {
                assert_eq!(g[e] as usize, ids.iter().filter(|&&x| x as usize == e).count());
                assert_eq!(g[experts + e], g[..e].iter().sum::<u32>());
                for i in 0..g[e] {
                    let s = g[2 * experts + (g[experts + e] + i) as usize] as usize;
                    assert_eq!(ids[s] as usize, e);
                    seen[s] = true;
                }
            }
            assert!(seen.iter().all(|&b| b));
        }
    }
    }
}

#[test]
fn qk_norm_rope_matches_separate_ops() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    let (t, h, hkv, d, rows, eps) = (3usize, 8usize, 2usize, 128usize, 64usize, 1e-6f32);
    let q = test_values(t * h * d, 41);
    let k = test_values(t * hkv * d, 42);
    let v = test_values(t * hkv * d, 43);
    let (qn, kn) = (test_values(d, 44), test_values(d, 45));
    let positions = [5u32, 6, 3];
    let bases = [0u32, 0, 32]; // row 2 in a second sequence
    let table = rope_table(rows as u32, d as u32, 1e6);
    let up = |v: &[f32]| upload_f32(&ctx, &sub, v).unwrap();
    let (rope, pb, bb) =
        (upload(&ctx, &sub, bytemuck::cast_slice(&table)).unwrap(), upload_u32(&ctx, &sub, &positions).unwrap(), upload_u32(&ctx, &sub, &bases).unwrap());
    let (qnb, knb) = (up(&qn), up(&kn));
    // Fused.
    let (q1, k1, v1) = (up(&q), up(&k), up(&v));
    let (kc1, vc1) = (up(&vec![0.0; rows * hkv * d]), up(&vec![0.0; rows * hkv * d]));
    run(&ctx, |rec, ar| {
        ops.qk_norm_rope(rec, ar, q1.whole(), k1.whole(), v1.whole(), qnb.whole(), knb.whole(), rope.whole(), pb.whole(), kc1.whole(), vc1.whole(), bb.whole(), t as u32, h as u32, hkv as u32, d as u32, eps)
    });
    // Separate ops.
    let (q2, k2, v2) = (up(&q), up(&k), up(&v));
    let (kc2, vc2) = (up(&vec![0.0; rows * hkv * d]), up(&vec![0.0; rows * hkv * d]));
    run(&ctx, |rec, ar| {
        ops.rms_norm(rec, ar, q2.whole(), qnb.whole(), q2.whole(), (t * h) as u32, d as u32, eps)?;
        ops.rms_norm(rec, ar, k2.whole(), knb.whole(), k2.whole(), (t * hkv) as u32, d as u32, eps)?;
        rec.barrier();
        ops.rope(rec, ar, q2.whole(), pb.whole(), rope.whole(), t as u32, h as u32, d as u32)?;
        ops.rope(rec, ar, k2.whole(), pb.whole(), rope.whole(), t as u32, hkv as u32, d as u32)?;
        rec.barrier();
        ops.kv_store(rec, ar, k2.whole(), v2.whole(), kc2.whole(), vc2.whole(), pb.whole(), bb.whole(), t as u32, (hkv * d) as u32)
    });
    for (a, b, what) in [(&q1, &q2, "q"), (&kc1, &kc2, "k cache"), (&vc1, &vc2, "v cache")] {
        let want: Vec<f64> = read_f32(&sub, b).iter().map(|&x| x as f64).collect();
        assert_close(&read_f32(&sub, a), &want, 1e-5, 1e-5, &format!("qk_norm_rope {what}"));
    }
}

/// M13 expert residency: a hot pass over the VRAM pool plus a cold pass over a second
/// buffer (shuffled indices) must equal one unmapped MoE dispatch, for the GEMV (every
/// column its own expert) and the grouped GEMM, on every GEMM path.
#[test]
fn moe_expert_map_two_passes() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let (experts, n, k, tokens, top) = (5usize, 96usize, 512usize, 30usize, 2usize);
    let slots = tokens * top;
    // Experts 1 and 3 are cold (cold buffer holds 3 then 1); 0, 2, 4 sit in the pool in order.
    let map = [0u32, EMAP_COLD | 1, 1, EMAP_COLD, 2];
    let (hot, cold) = ([0usize, 2, 4], [3usize, 1]);
    let ids: Vec<u32> = (0..slots).map(|s| ((s * 7 + s / 3) % experts) as u32).collect();
    let x = test_values(tokens * k, 61);
    for scalar in [false, true] {
        let mut ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
        if scalar {
            ops.disable_coopmat();
        } else if !ops.uses_coopmat() {
            continue;
        }
        for q in [QType::Q4K, QType::Q6K] {
            let wb = random_weights(q, experts * n, k, 62);
            let per = wb.len() / experts;
            let pick = |es: &[usize]| -> Vec<u8> { es.iter().flat_map(|&e| wb[e * per..(e + 1) * per].to_vec()).collect() };
            let (w, pool, coldb) = (upload(&ctx, &sub, &wb).unwrap(), upload(&ctx, &sub, &pick(&hot)).unwrap(), upload(&ctx, &sub, &pick(&cold)).unwrap());
            let (xb, idb, mapb) = (upload_f32(&ctx, &sub, &x).unwrap(), upload_u32(&ctx, &sub, &ids).unwrap(), upload_u32(&ctx, &sub, &map).unwrap());
            let grp = upload_u32(&ctx, &sub, &vec![u32::MAX; moe_group_words(slots as u32, experts as u32) as usize]).unwrap();
            let (want, got) = (zeros(&ctx, &sub, slots * n).unwrap(), zeros(&ctx, &sub, slots * n).unwrap());
            let hotm = Some(EMap { map: mapb.whole(), pass: EPass::Hot });
            let coldm = Some(EMap { map: mapb.whole(), pass: EPass::Cold });
            // GEMV: slot s reads token s / top.
            run(&ctx, |rec, ar| {
                let g = |rec: &mut Recorder, ar: &mut DescriptorArena, wr, y, m| ops.gemv_mapped(rec, ar, q, wr, xb.whole(), XIn::Plain, y, Some(idb.whole()), m, n as u32, k as u32, slots as u32, top as u32, false);
                g(rec, ar, w.whole(), want.whole(), None)?;
                g(rec, ar, pool.whole(), got.whole(), hotm)?;
                g(rec, ar, coldb.whole(), got.whole(), coldm)
            });
            assert_eq!(read_f32(&sub, &got), read_f32(&sub, &want), "gemv mapped {}", q.label());
            // Grouped GEMM.
            let (want, got) = (zeros(&ctx, &sub, slots * n).unwrap(), zeros(&ctx, &sub, slots * n).unwrap());
            run(&ctx, |rec, ar| {
                ops.moe_group(rec, ar, idb.whole(), grp.whole(), slots as u32, experts as u32)?;
                rec.barrier();
                let g = |rec: &mut Recorder, ar: &mut DescriptorArena, wr, y, m| {
                    ops.gemm_q_mapped(rec, ar, q, wr, xb.whole(), y, Some((grp.whole(), experts as u32)), m, slots as u32, n as u32, k as u32, top as u32, false)
                };
                g(rec, ar, w.whole(), want.whole(), None)?;
                g(rec, ar, pool.whole(), got.whole(), hotm)?;
                g(rec, ar, coldb.whole(), got.whole(), coldm)
            });
            assert_eq!(read_f32(&sub, &got), read_f32(&sub, &want), "gemm mapped {} scalar={scalar}", q.label());
        }
    }
}

/// M13 multi-column GEMV: dense batches (GEMV_NCOL columns per workgroup) and expert-grouped
/// slots (with hot/cold residency passes) give bit-identical results to one column per
/// workgroup (the per-column path with expert ids), for every input mode and weight type.
#[test]
fn gemv_multi_column_matches_single() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    let (experts, n, tokens, top) = (5usize, 96usize, 7usize, 3usize);
    let slots = tokens * top;
    let map = [0u32, EMAP_COLD | 1, 1, EMAP_COLD, 2];
    let (hot, cold) = ([0usize, 2, 4], [3usize, 1]);
    // Skewed routing so experts get 1..many slots (tiles of 1..4 columns).
    let ids: Vec<u32> = (0..slots).map(|s| [0u32, 0, 2, 0, 3, 1, 0, 2, 4][(s * 5 + s / 4) % 9]).collect();
    for k in [512usize, 768] {
        let norm = test_values(k, 71);
        let nb = upload_f32(&ctx, &sub, &norm).unwrap();
        for q in [QType::F32, QType::Q4K, QType::Q6K] {
            let wb = random_weights(q, experts * n, k, 72);
            let per = wb.len() / experts;
            let pick = |es: &[usize]| -> Vec<u8> { es.iter().flat_map(|&e| wb[e * per..(e + 1) * per].to_vec()).collect() };
            let (w, pool, coldb) = (upload(&ctx, &sub, &wb).unwrap(), upload(&ctx, &sub, &pick(&hot)).unwrap(), upload(&ctx, &sub, &pick(&cold)).unwrap());
            let (idb, mapb) = (upload_u32(&ctx, &sub, &ids).unwrap(), upload_u32(&ctx, &sub, &map).unwrap());
            let zero_ids = upload_u32(&ctx, &sub, &vec![0u32; slots]).unwrap();
            for (mode, xin) in [("plain", XIn::Plain), ("rmsnorm", XIn::RmsNorm { weight: nb.whole(), eps: 1e-6 }), ("swiglu", XIn::SwiGlu)] {
                let width = if mode == "swiglu" { 2 * k } else { k };
                let xb = upload_f32(&ctx, &sub, &test_values(slots * width, 73)).unwrap();
                // Dense, `tokens` columns: multi-column vs per-column (expert ids all 0).
                let (want, got) = (zeros(&ctx, &sub, tokens * n).unwrap(), zeros(&ctx, &sub, tokens * n).unwrap());
                run(&ctx, |rec, ar| {
                    ops.gemv_mapped(rec, ar, q, w.whole(), xb.whole(), xin, want.whole(), Some(zero_ids.whole()), None, n as u32, k as u32, tokens as u32, 1, false)?;
                    ops.gemv_cols(rec, ar, q, w.whole(), xb.whole(), xin, got.whole(), None, None, n as u32, k as u32, tokens as u32, 1, false, true)
                });
                assert_eq!(read_f32(&sub, &got), read_f32(&sub, &want), "dense multi-column {} k={k} {mode}", q.label());
                // Grouped MoE slots (x_div = top for plain / norm inputs, 1 for SwiGLU rows),
                // hot + cold passes vs per-column unmapped.
                let x_div = if mode == "swiglu" { 1 } else { top as u32 };
                let grp = upload_u32(&ctx, &sub, &vec![u32::MAX; moe_group_words(slots as u32, experts as u32) as usize]).unwrap();
                let (want, got) = (zeros(&ctx, &sub, slots * n).unwrap(), zeros(&ctx, &sub, slots * n).unwrap());
                run(&ctx, |rec, ar| {
                    ops.gemv_mapped(rec, ar, q, w.whole(), xb.whole(), xin, want.whole(), Some(idb.whole()), None, n as u32, k as u32, slots as u32, x_div, false)?;
                    ops.moe_group_gemv(rec, ar, idb.whole(), grp.whole(), slots as u32, experts as u32)?;
                    rec.barrier();
                    let g = |rec: &mut Recorder, ar: &mut DescriptorArena, wr, m| {
                        ops.gemv_grouped(rec, ar, q, wr, xb.whole(), xin, got.whole(), (grp.whole(), experts as u32), m, n as u32, k as u32, slots as u32, x_div, false)
                    };
                    g(rec, ar, pool.whole(), Some(EMap { map: mapb.whole(), pass: EPass::Hot }))?;
                    g(rec, ar, coldb.whole(), Some(EMap { map: mapb.whole(), pass: EPass::Cold }))
                });
                assert_eq!(read_f32(&sub, &got), read_f32(&sub, &want), "grouped multi-column {} k={k} {mode}", q.label());
            }
        }
    }
}

/// Int8 MoE GEMV (quant_q8 + gemv_dot_grouped) vs the f32 per-slot GEMV: same routing,
/// input modes and residency passes; x is rounded to int8 per 32 values, so the check is
/// relative error of the whole output (≈ 0.5% expected), which any indexing bug would blow.
#[test]
fn gemv_dot_matches_f32() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    if !ops.has_gemv_dot() {
        eprintln!("skipping: no accelerated int8 dot product");
        return;
    }
    let (experts, n, tokens, top) = (5usize, 200usize, 13usize, 3usize);
    let slots = tokens * top;
    let map = [0u32, EMAP_COLD | 1, 1, EMAP_COLD, 2];
    let (hot, cold) = ([0usize, 2, 4], [3usize, 1]);
    // Skewed routing: expert 0 gets more than DOT_NCOL slots (several tiles).
    let ids: Vec<u32> = (0..slots).map(|s| [0u32, 0, 2, 0, 3, 1, 0, 2, 4][(s * 5 + s / 4) % 9]).collect();
    for k in [256usize, 768, 2048] {
        let norm = test_values(k, 81);
        let nb = upload_f32(&ctx, &sub, &norm).unwrap();
        for q in [QType::Q4K, QType::Q6K] {
            let wb = random_weights(q, experts * n, k, 82);
            let per = wb.len() / experts;
            let pick = |es: &[usize]| -> Vec<u8> { es.iter().flat_map(|&e| wb[e * per..(e + 1) * per].to_vec()).collect() };
            let (w, pool, coldb) = (upload(&ctx, &sub, &wb).unwrap(), upload(&ctx, &sub, &pick(&hot)).unwrap(), upload(&ctx, &sub, &pick(&cold)).unwrap());
            let (idb, mapb) = (upload_u32(&ctx, &sub, &ids).unwrap(), upload_u32(&ctx, &sub, &map).unwrap());
            for (mode, xin) in [("plain", XIn::Plain), ("rmsnorm", XIn::RmsNorm { weight: nb.whole(), eps: 1e-6 }), ("swiglu", XIn::SwiGlu)] {
                let width = if mode == "swiglu" { 2 * k } else { k };
                let x_div = if mode == "swiglu" { 1 } else { top as u32 };
                let xrows = slots / x_div as usize;
                let xb = upload_f32(&ctx, &sub, &test_values(xrows * width, 83)).unwrap();
                let qs = zeros(&ctx, &sub, xrows * k / 2).unwrap(); // q and residual planes
                let ds = zeros(&ctx, &sub, xrows * k / 16).unwrap();
                let grp = upload_u32(&ctx, &sub, &vec![u32::MAX; moe_group_words(slots as u32, experts as u32) as usize]).unwrap();
                let (want, got) = (zeros(&ctx, &sub, slots * n).unwrap(), zeros(&ctx, &sub, slots * n).unwrap());
                run(&ctx, |rec, ar| {
                    ops.gemv_mapped(rec, ar, q, w.whole(), xb.whole(), xin, want.whole(), Some(idb.whole()), None, n as u32, k as u32, slots as u32, x_div, false)?;
                    ops.quant_q8(rec, ar, xb.whole(), xin, qs.whole(), ds.whole(), xrows as u32, k as u32)?;
                    ops.moe_group_dot(rec, ar, idb.whole(), grp.whole(), slots as u32, experts as u32)?;
                    rec.barrier();
                    let g = |rec: &mut Recorder, ar: &mut DescriptorArena, wr, m| {
                        ops.gemv_dot_grouped(rec, ar, q, wr, (qs.whole(), ds.whole()), got.whole(), (grp.whole(), experts as u32), m, n as u32, k as u32, slots as u32, x_div, false)
                    };
                    g(rec, ar, pool.whole(), Some(EMap { map: mapb.whole(), pass: EPass::Hot }))?;
                    g(rec, ar, coldb.whole(), Some(EMap { map: mapb.whole(), pass: EPass::Cold }))
                });
                let (got, want) = (read_f32(&sub, &got), read_f32(&sub, &want));
                let what = format!("gemv_dot {} k={k} {mode}", q.label());
                assert!(got.iter().all(|v| v.is_finite()), "{what}: non-finite output (slot not written?)");
                let err: f64 = got.iter().zip(&want).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>().sqrt();
                let norm: f64 = want.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
                eprintln!("{what}: rel err {:.2e}", err / norm);
                assert!(err / norm < 1.5e-2, "{what}: rel err {:.3e}", err / norm);
            }
        }
    }
}

/// M13 f16 KV cache: the KV store writes each value rounded to f16 at its row.
#[test]
fn kv_store_f16() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let mut ops = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    if ops.enable_kv_f16().is_err() {
        return;
    }
    assert_eq!(ops.kv_bytes(), 2);
    let (t, width, rows) = (3usize, 1024usize, 20usize);
    let k = test_values(t * width, 21);
    let v = test_values(t * width, 22);
    let positions = [7u32, 2, 9];
    let bases = [0u32, 10, 0];
    let (kb, vb) = (upload_f32(&ctx, &sub, &k).unwrap(), upload_f32(&ctx, &sub, &v).unwrap());
    let pb = upload_u32(&ctx, &sub, &positions).unwrap();
    let bb = upload_u32(&ctx, &sub, &bases).unwrap();
    let kc = upload(&ctx, &sub, &vec![0u8; rows * width * 2]).unwrap();
    let vc = upload(&ctx, &sub, &vec![0u8; rows * width * 2]).unwrap();
    run(&ctx, |rec, ar| ops.kv_store(rec, ar, kb.whole(), vb.whole(), kc.whole(), vc.whole(), pb.whole(), bb.whole(), t as u32, width as u32));
    for (src, buf) in [(&k, &kc), (&v, &vc)] {
        let got: Vec<u16> = bytemuck::cast_slice(&sub.download(buf).unwrap()).to_vec();
        for (ti, &p) in positions.iter().enumerate() {
            for i in 0..width {
                assert_eq!(got[(bases[ti] + p) as usize * width + i], f32_to_f16(src[ti * width + i]), "kv_store_f16 t={ti} i={i}");
            }
        }
    }
}

/// Split-K (dense tensor-core GEMM at small m) only reorders f32 sums of the same f16
/// products, so it must match the unsplit GEMM to f32 rounding, far tighter than the f16
/// tolerance of `gemm_q_dense_and_grouped`. Catches a lost or doubled block at a slice
/// boundary (the Q6_K loader works in 128-value halves loaded two slabs ahead).
#[test]
fn gemm_splitk_matches_unsplit() {
    let Some(Env { ctx }) = env() else { return };
    let sub = Submitter::new(&ctx).unwrap();
    let split = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    if !split.uses_coopmat() {
        return;
    }
    // MAFIC_SPLITK is read when Ops is built.
    std::env::set_var("MAFIC_SPLITK", "1");
    let plain = Ops::new(&ctx, GemvConfigs::default()).unwrap();
    std::env::remove_var("MAFIC_SPLITK");
    for q in QTYPES {
        for (m, n, k) in [(8usize, 512usize, 2048usize), (5, 200, 768), (16, 1024, 4096)] {
            let wb = random_weights(q, n, k, 31);
            let w = upload(&ctx, &sub, &wb).unwrap();
            let a = test_values(m * k, 32);
            let c0 = test_values(m * n, 33);
            let ab = upload_f32(&ctx, &sub, &a).unwrap();
            let mut outs = Vec::new();
            for (ops, acc) in [(&split, true), (&plain, true), (&split, false), (&plain, false)] {
                let cb = upload_f32(&ctx, &sub, &c0).unwrap();
                run(&ctx, |rec, ar| ops.gemm_q(rec, ar, q, w.whole(), ab.whole(), cb.whole(), None, m as u32, n as u32, k as u32, 1, acc));
                outs.push(read_f32(&sub, &cb));
            }
            for (x, y, what) in [(&outs[0], &outs[1], "accumulate"), (&outs[2], &outs[3], "overwrite")] {
                let scale = y.iter().fold(0f32, |s, v| s.max(v.abs())).max(1e-6);
                let diff = x.iter().zip(y).fold(0f32, |d, (a, b)| d.max((a - b).abs()));
                assert!(
                    diff <= 2e-5 * scale, // observed ≤ 6.5e-6 relative (4090); a lost block is ~1e-1
                    "{} m={m} n={n} k={k} {what}: split vs unsplit max |Δ| {diff:e} (scale {scale:e})",
                    q.label()
                );
            }
        }
    }
}
