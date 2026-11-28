//! M9 CPU reference forward for the Qwen3 family, independent of the GPU path.
//!
//! Weights are dequantized to f32 (exact for Q4_K/Q6_K) and every dot product, norm,
//! softmax and RoPE angle is computed in f64. The prompt is processed **one layer at a time
//! across all tokens**, so only one layer's weights are in memory at once and the file is
//! read once per run. Slow (seconds per token on the 30B) but meant for short prompts.

use anyhow::{ensure, Context, Result};
use std::thread;

use vulkan_llm_gguf::GgufFile;
use vulkan_llm_kernels::quant::{dequantize, QType};

use crate::model::{Arch, ModelConfig};

/// What the reference produces for a prompt of `T` tokens.
pub struct RefOutput {
    /// Residual stream after each layer: `[layer][T * dim]`.
    pub hidden: Vec<Vec<f32>>,
    /// MoE: selected experts per layer, `[layer][T * k]` (per token, descending weight).
    pub expert_ids: Vec<Vec<u32>>,
    /// MoE: router probabilities (post-softmax) per layer, `[layer][T * n_expert]`.
    pub router_probs: Vec<Vec<f32>>,
    /// Logits for each position in `logits_at`: `[i][vocab]`.
    pub logits: Vec<Vec<f32>>,
}

struct Mat {
    q: QType,
    bytes: Vec<u8>,
    /// Columns (inner dim) and rows per expert.
    k: usize,
    n: usize,
}

impl Mat {
    fn row_bytes(&self) -> usize {
        self.q.matrix_bytes(1, self.k)
    }
    /// `x` is `[cols][k]`; returns `[cols][n]` for expert `e`.
    fn matmul(&self, e: usize, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let rb = self.row_bytes();
        let base = e * self.n * rb;
        let threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(self.n.max(1));
        let per = self.n.div_ceil(threads);
        let mut out = vec![vec![0f32; self.n]; x.len()];
        let parts: Vec<(usize, Vec<f32>)> = thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|ti| {
                    let (r0, r1) = (ti * per, ((ti + 1) * per).min(self.n));
                    s.spawn(move || {
                        let mut res = Vec::with_capacity((r1.saturating_sub(r0)) * x.len());
                        for r in r0..r1 {
                            let w = dequantize(self.q, &self.bytes[base + r * rb..base + (r + 1) * rb]);
                            for xc in x {
                                res.push(dot(&w, xc) as f32);
                            }
                        }
                        (r0, res)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (r0, res) in parts {
            for (i, v) in res.into_iter().enumerate() {
                out[i % x.len()][r0 + i / x.len()] = v;
            }
        }
        out
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

fn read_mat(g: &GgufFile, name: &str) -> Result<Mat> {
    let t = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    let q = read_mat_type(t)?;
    Ok(Mat { q, bytes: g.read_tensor(t)?, k: t.dims[0] as usize, n: t.dims.get(1).copied().unwrap_or(1) as usize })
}

fn read_vec(g: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let m = read_mat(g, name)?;
    ensure!(m.q == QType::F32, "{name}: expected f32");
    Ok(bytemuck::cast_slice::<u8, f32>(&m.bytes).to_vec())
}

/// In-place RMS norm of each `width`-slice of `x` (f64 math).
fn rms_norm(x: &mut [f32], w: &[f32], width: usize, eps: f32) {
    for row in x.chunks_exact_mut(width) {
        let ss: f64 = row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / width as f64;
        let r = 1.0 / (ss + eps as f64).sqrt();
        for (v, &g) in row.iter_mut().zip(w) {
            *v = (*v as f64 * r * g as f64) as f32;
        }
    }
}

/// NeoX RoPE on each `head_dim` slice of `x` at position `pos`.
fn rope(x: &mut [f32], head_dim: usize, pos: usize, base: f64) {
    let half = head_dim / 2;
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let theta = pos as f64 * base.powf(-2.0 * i as f64 / head_dim as f64);
            let (s, c) = theta.sin_cos();
            let (a, b) = (head[i] as f64, head[i + half] as f64);
            head[i] = (a * c - b * s) as f32;
            head[i + half] = (a * s + b * c) as f32;
        }
    }
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// Run the reference over `tokens` (positions `0..T`) and compute logits at `logits_at`.
pub fn forward(g: &GgufFile, cfg: &ModelConfig, tokens: &[u32], logits_at: &[usize]) -> Result<RefOutput> {
    let t_n = tokens.len();
    let (dim, hd) = (cfg.dim as usize, cfg.head_dim as usize);
    let (nh, nkv) = (cfg.n_head as usize, cfg.n_kv_head as usize);
    let qd = nh * hd;
    let eps = cfg.eps;

    // Embedding rows.
    let emb = g.tensor("token_embd.weight").context("token_embd")?;
    let emb_q = read_mat_type(emb)?;
    let row_bytes = emb_q.matrix_bytes(1, dim);
    let mut x: Vec<Vec<f32>> = Vec::with_capacity(t_n);
    for &tok in tokens {
        let mut b = vec![0u8; row_bytes];
        g.read_range(emb, tok as u64 * row_bytes as u64, &mut b)?;
        x.push(dequantize(emb_q, &b));
    }

    let mut out = RefOutput { hidden: vec![], expert_ids: vec![], router_probs: vec![], logits: vec![] };
    for li in 0..cfg.n_layer as usize {
        let p = |s: &str| format!("blk.{li}.{s}.weight");
        // ---- attention ----
        let mut h = x.clone();
        let attn_norm = read_vec(g, &p("attn_norm"))?;
        for r in &mut h {
            rms_norm(r, &attn_norm, dim, eps);
        }
        let mut q = read_mat(g, &p("attn_q"))?.matmul(0, &h);
        let mut k = read_mat(g, &p("attn_k"))?.matmul(0, &h);
        let v = read_mat(g, &p("attn_v"))?.matmul(0, &h);
        let (qn, kn) = (read_vec(g, &p("attn_q_norm"))?, read_vec(g, &p("attn_k_norm"))?);
        for (t, (qr, kr)) in q.iter_mut().zip(k.iter_mut()).enumerate() {
            rms_norm(qr, &qn, hd, eps);
            rms_norm(kr, &kn, hd, eps);
            rope(qr, hd, t, cfg.rope_base);
            rope(kr, hd, t, cfg.rope_base);
        }
        let scale = 1.0 / (hd as f64).sqrt();
        let group = nh / nkv;
        let attn: Vec<Vec<f32>> = (0..t_n)
            .map(|t| {
                let mut o = vec![0f32; qd];
                for hh in 0..nh {
                    let kh = hh / group;
                    let qv = &q[t][hh * hd..(hh + 1) * hd];
                    let s: Vec<f64> = (0..=t).map(|j| dot(qv, &k[j][kh * hd..(kh + 1) * hd]) * scale).collect();
                    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = s.iter().map(|&v| (v - m).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for d in 0..hd {
                        let acc: f64 = (0..=t).map(|j| e[j] * v[j][kh * hd + d] as f64).sum();
                        o[hh * hd + d] = (acc / z) as f32;
                    }
                }
                o
            })
            .collect();
        let o = read_mat(g, &p("attn_output"))?.matmul(0, &attn);
        for (xr, orow) in x.iter_mut().zip(&o) {
            for (a, &b) in xr.iter_mut().zip(orow) {
                *a = (*a as f64 + b as f64) as f32;
            }
        }

        // ---- feed-forward ----
        let mut h = x.clone();
        let ffn_norm = read_vec(g, &p("ffn_norm"))?;
        for r in &mut h {
            rms_norm(r, &ffn_norm, dim, eps);
        }
        let y: Vec<Vec<f32>> = match cfg.arch {
            Arch::Qwen3 => {
                let gt = read_mat(g, &p("ffn_gate"))?.matmul(0, &h);
                let up = read_mat(g, &p("ffn_up"))?.matmul(0, &h);
                let act: Vec<Vec<f32>> = gt
                    .iter()
                    .zip(&up)
                    .map(|(a, b)| a.iter().zip(b).map(|(&a, &b)| (silu(a as f64) * b as f64) as f32).collect())
                    .collect();
                read_mat(g, &p("ffn_down"))?.matmul(0, &act)
            }
            Arch::Qwen3Moe => {
                let kk = cfg.n_expert_used as usize;
                let ne = cfg.n_expert as usize;
                let logits = read_mat(g, &p("ffn_gate_inp"))?.matmul(0, &h);
                let mut ids_l = Vec::with_capacity(t_n * kk);
                let mut probs_l = Vec::with_capacity(t_n * ne);
                let mut sel: Vec<Vec<(usize, f64)>> = Vec::with_capacity(t_n);
                for lr in &logits {
                    let m = lr.iter().map(|&v| v as f64).fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = lr.iter().map(|&v| (v as f64 - m).exp()).collect();
                    let z: f64 = e.iter().sum();
                    let pr: Vec<f64> = e.iter().map(|v| v / z).collect();
                    probs_l.extend(pr.iter().map(|&v| v as f32));
                    let mut order: Vec<usize> = (0..ne).collect();
                    order.sort_by(|&a, &b| pr[b].total_cmp(&pr[a]).then(a.cmp(&b)));
                    let top: Vec<(usize, f64)> = order[..kk].iter().map(|&i| (i, pr[i])).collect();
                    let s: f64 = top.iter().map(|t| t.1).sum();
                    ids_l.extend(top.iter().map(|t| t.0 as u32));
                    sel.push(top.into_iter().map(|(i, w)| (i, w / s)).collect());
                }
                out.expert_ids.push(ids_l);
                out.router_probs.push(probs_l);
                let (gm, um, dm) =
                    (read_mat(g, &p("ffn_gate_exps"))?, read_mat(g, &p("ffn_up_exps"))?, read_mat(g, &p("ffn_down_exps"))?);
                let mut y = vec![vec![0f64; dim]; t_n];
                for e in 0..ne {
                    let users: Vec<(usize, f64)> = sel
                        .iter()
                        .enumerate()
                        .filter_map(|(t, s)| s.iter().find(|p| p.0 == e).map(|p| (t, p.1)))
                        .collect();
                    if users.is_empty() {
                        continue;
                    }
                    let xs: Vec<Vec<f32>> = users.iter().map(|&(t, _)| h[t].clone()).collect();
                    let gt = gm.matmul(e, &xs);
                    let up = um.matmul(e, &xs);
                    let act: Vec<Vec<f32>> = gt
                        .iter()
                        .zip(&up)
                        .map(|(a, b)| a.iter().zip(b).map(|(&a, &b)| (silu(a as f64) * b as f64) as f32).collect())
                        .collect();
                    let d = dm.matmul(e, &act);
                    for (&(t, w), dr) in users.iter().zip(&d) {
                        for (acc, &v) in y[t].iter_mut().zip(dr) {
                            *acc += w * v as f64;
                        }
                    }
                }
                y.into_iter().map(|r| r.into_iter().map(|v| v as f32).collect()).collect()
            }
        };
        for (xr, yr) in x.iter_mut().zip(&y) {
            for (a, &b) in xr.iter_mut().zip(yr) {
                *a = (*a as f64 + b as f64) as f32;
            }
        }
        out.hidden.push(x.concat());
        log::debug!("reference: layer {li} done");
    }

    let norm = read_vec(g, "output_norm.weight")?;
    let mut fin: Vec<Vec<f32>> = logits_at.iter().map(|&i| x[i].clone()).collect();
    for r in &mut fin {
        rms_norm(r, &norm, dim, eps);
    }
    let head = read_mat(g, "output.weight").or_else(|_| read_mat(g, "token_embd.weight"))?;
    out.logits = head.matmul(0, &fin);
    Ok(out)
}

fn read_mat_type(t: &vulkan_llm_gguf::TensorInfo) -> Result<QType> {
    Ok(match t.ggml_type {
        vulkan_llm_gguf::GgmlType::F32 => QType::F32,
        vulkan_llm_gguf::GgmlType::Q4K => QType::Q4K,
        vulkan_llm_gguf::GgmlType::Q6K => QType::Q6K,
        other => anyhow::bail!("{}: type {other:?} unsupported", t.name),
    })
}
