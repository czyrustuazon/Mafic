//! M6 op tests: every op against a CPU reference. Skips without a Vulkan 1.3 device.
//! Run with `--release` (the references are slow in debug).

use anyhow::Result;
use vulkan_llm_kernels::ops::{rope_table, GemvConfigs, Ops};
use vulkan_llm_kernels::quant::{dequantize, f16_to_f32, f32_to_f16, random_weights, QType, QK};
use vulkan_llm_kernels::reference::test_values;
use vulkan_llm_kernels::GemvConfig;
use vulkan_llm_runtime::{AsRange, DescriptorArena, DeviceBuffer, DeviceContext, Recorder, Submitter};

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
            let got: Vec<f32> = bytemuck::cast_slice::<u8, u16>(&sub.download(&outh).unwrap())
                .iter()
                .map(|&h| f16_to_f32(h))
                .collect();
            let want: Vec<f64> = wf.iter().map(|&v| f16_to_f32(f32_to_f16(v)) as f64).collect();
            assert_close(&got, &want, 0.0, 1e-6, &format!("dequant_f16 {}", q.label()));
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
    let (t, h, hkv, d, ctx_len, pos0) = (3usize, 8usize, 2usize, 128usize, 300usize, 200usize);
    let q = test_values(t * h * d, 11);
    let kc = test_values(ctx_len * hkv * d, 12);
    let vc = test_values(ctx_len * hkv * d, 13);
    let qb = upload_f32(&ctx, &sub, &q).unwrap();
    let kb = upload_f32(&ctx, &sub, &kc).unwrap();
    let vb = upload_f32(&ctx, &sub, &vc).unwrap();
    let out = zeros(&ctx, &sub, t * h * d).unwrap();
    let scores = zeros(&ctx, &sub, t * h * ctx_len).unwrap();
    run(&ctx, |rec, ar| {
        ops.attention(
            rec, ar, qb.whole(), kb.whole(), vb.whole(), out.whole(), scores.whole(),
            t as u32, h as u32, hkv as u32, d as u32, ctx_len as u32, pos0 as u32,
        )
    });
    let scale = 1.0 / (d as f64).sqrt();
    let mut want = vec![0f64; t * h * d];
    for ti in 0..t {
        let n_kv = pos0 + ti + 1;
        for hi in 0..h {
            let g = hi / (h / hkv);
            let qrow = &q[(ti * h + hi) * d..][..d];
            let s: Vec<f64> = (0..n_kv)
                .map(|j| {
                    let krow = &kc[(j * hkv + g) * d..][..d];
                    qrow.iter().zip(krow).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale
                })
                .collect();
            let m = s.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = s.iter().map(|&v| (v - m).exp()).collect();
            let l: f64 = e.iter().sum();
            for di in 0..d {
                want[(ti * h + hi) * d + di] =
                    (0..n_kv).map(|j| e[j] * vc[(j * hkv + g) * d + di] as f64).sum::<f64>() / l;
            }
        }
    }
    assert_close(&read_f32(&sub, &out), &want, 1e-4, 1e-5, "attention");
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
