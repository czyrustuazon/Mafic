# M13 sweep: Qwen3-Coder-30B-A3B Q4_K_M at a 16 GB cap (2026-11-29)

## Update 2026-12-04: split-K batched decode

Batched decode now runs the dense projections on the split-K tensor-core GEMM from 4 rows,
and the MoE experts from 16 rows. The configuration is the same as the M15 repro suite
`30b-16g`, median of 3 runs. llama.cpp numbers are the best fitting CUDA configs below,
unchanged.

| B | decode ours (was) | decode llama.cpp CUDA | ratio (was) |
|---|---|---|---|
| 1 | 138 (143) | 95 | 1.45× (1.51×) |
| 8 | **361** (295) | 225 | **1.60×** (1.31×) |
| 16 | **541** (346) | 282 | **1.92×** (1.23×) |
| 32 | 823 (777) | 147 | 5.6× (5.3×) |
| 64 | 1238 (1215) | 237 | 5.2× (5.1×) |

Prefill is unchanged (2145 / 5388 / 8475 / 8480 / 8450). B=1 is within the session drift
noted in [repro/README.md](../../repro/README.md).

## Final: prefill GEMM rewrite (M13 closed)

Same config: 64-sequence context, 28 experts per layer cold, peak 15.83 GiB, chunk 2048. The
tensor-core `gemm_qcm` was rewritten (commit 65e4f26). It runs prefill and, at B ≥ 32, the
batched decode GEMMs. Logs: [r1](ours16-gemm-r1.txt), [r2](ours16-gemm-r2.txt), and the
other session's [single run](ours16-gemm.txt). The llama.cpp column is the best fitting
config per row from every sweep, at any ubatch up to 4096.

| B | decode ours | decode llama.cpp CUDA | ratio | prefill ours (r1 / r2) | prefill llama.cpp CUDA | ratio |
|---|---|---|---|---|---|---|
| 1 | **143** | 95 | 1.51× | **2234** / 2206 | 148 | 15.0× |
| 8 | **295** | 225 | 1.31× | **5416** / 5423 | 1727 | 3.14× |
| 16 | **346** | 282 | 1.23× | **8356** / 8305 | 2756 | 3.02× |
| 32 | **777** | 147 | 5.3× | **8320** / 8440 | 4167 (ub 4096) | 2.01× |
| 64 | **1215** | 237 | 5.1× | **8348** / 8374 | 5039 (ub 4096) | **1.66×** |
| best over B | **1215** | 282 | **4.3×** | **8440** | 5039 | **1.67×** |

- **Targets.** Both M13 targets are now met in every row: prefill ≥ 1.5× and best batched
  decode ≥ 1.3×.
- **Correctness** ([verify log](ours16-gemm-verify.txt)). With each sequence's greedy tokens
  compared against running it alone: B=8 8/8, B=32 29/32, B=64 58/64. These are the same
  near-tie flips as before the GEMM change.
- **Single prompt at the cap** ([log](ours16-gemm-bench.txt), 18 cold). A 546-token prompt
  runs at 4060 tok/s (was 3298 at 491 tokens) and an 841-token prompt at 5027. llama.cpp's
  pp512 was ≈ 1670 even at ncmoe 10, which doesn't fit the cap.

## Earlier: 4096-token chunks, and llama.cpp at ub 4096

We re-ran our side on the current build (async swaps + multi-column LM head) at both chunk
sizes. Logs: [ours16-mc-b2048.txt](ours16-mc-b2048.txt), [ours16-mc-b4096.txt](ours16-mc-b4096.txt).
We also swept llama.cpp CUDA at `-b 4096 -ub 4096`. Logs: `cuda-ncmoe{20,22,24}-ub4096[r].txt`.
The `r` logs are a clean re-run: the first pass of our side overlapped another GPU job, and
those numbers were discarded.

**Peak VRAM at ub 4096.**

| ncmoe | Peak (GiB over baseline) | Fits our cap? |
|---|---|---|
| 20 | 16.54 | no |
| 22 | 15.84 | yes |
| 24 | 15.16 | yes |

**Our chunk size makes no difference.** At B=64, 4096-token chunks give 5099 tok/s and
2048-token chunks give 5190. The 4096 run keeps 29 experts per layer cold, against 28 at
2048, and decode is the same at both sizes. So we keep 2048. Prefill at B ≥ 16 levels off at
about 5200 tok/s, which points at GEMM speed as the limit, not chunk size.

**llama.cpp gains a lot from ub 4096.** The ub 4096 configs that fit raise llama.cpp's best
prefill at B=32 from 3246 to 4167 (ncmoe 24) and at B=64 from 3364 to 5039 (ncmoe 22). At
B ≤ 16 its earlier ub 512–2048 configs stay the best. The cost is decode: 163 tok/s at B=64
with ub 4096.

**Ours (chunk 2048) against the best llama.cpp CUDA config that fits, at any ubatch:**

| B | decode ours | decode llama.cpp CUDA | ratio | prefill ours | prefill llama.cpp CUDA | ratio |
|---|---|---|---|---|---|---|
| 1 | **142** | 95 | 1.49× | **1404** | 148 | 9.5× |
| 8 | **293** | 225 | 1.30× | **4692** | 1727 | 2.72× |
| 16 | **344** | 282 | 1.22× | **5233** | 2756 | 1.90× |
| 32 | **521** | 147 | 3.5× | **5173** | 4167 (ub 4096) | 1.24× |
| 64 | **796** | 237 | 3.4× | **5190** | 5039 (ub 4096) | **1.03×** |

We are still ahead in every row. Large-batch prefill, though, is now close to a tie against
ub 4096: the two ub 4096 runs at ncmoe 22 gave 4671 and 5039 at B=64. Prefill reaches ≥ 1.5×
only at B ≤ 16. Within the cap, llama.cpp cannot get its best decode and its best prefill
from the same config. Its ub 4096 config decodes at 163 tok/s at B=64, against our 796.

## Earlier: async swaps + multi-column LM head

Same config ([log](ours16-async-mc.txt)). The LM head now reads its weights once per 4
decode rows, and gemv_q was re-tuned.

| B | decode ours | decode llama.cpp CUDA | ratio | prefill ours | prefill llama.cpp CUDA | ratio |
|---|---|---|---|---|---|---|
| 1 | **151** | 95 | 1.59× | **1435** | 148 | 9.7× |
| 8 | **291** | 225 | 1.29× | **4479** | 1727 | 2.59× |
| 16 | **339** | 282 | 1.20× | **4989** | 2756 | 1.81× |
| 32 | **515** | 147 | 3.5× | **4946** | 3246 | 1.52× |
| 64 | **788** | 237 | 3.3× | **4975** | 3364 | 1.48× |

## Update: async expert swaps

Same config as the f16 table below ([log](ours16-async.txt)). Prefills of ≥ 8 sequences now
settle the expert pools during decode instead of before returning; swap copies never block
a call.

| B | decode ours | decode llama.cpp CUDA | prefill ours | prefill llama.cpp CUDA | prefill ratio |
|---|---|---|---|---|---|
| 1 | 136 | 95 | 1357 | 148 | 9.2× |
| 8 | 267 | 225 | **4499** | 1727 | 2.61× |
| 16 | 308 | 282 | **4950** | 2756 | 1.80× |
| 32 | 502 | 147 | **4909** | 3246 | 1.51× |
| 64 | 768 | 237 | **4961** | 3364 | 1.47× |

Decode is unchanged within run-to-run noise (±2–3%). Prefill at B ≥ 8 gains 8–19% over a
synchronous settle in the same session (3785/4589/4612/4692).

## Current result (f16 KV + chunk-independent scratch)

After the first sweep (below), three changes landed:
- **f16 KV cache:** 1.5 GiB instead of 3 GiB at 64 sequences.
- **Attention scratch sized to the path that uses it:** split-KV runs only on decode rows,
  so 2048-token chunks no longer reserve 1.1 GB.
- **2048-token default chunk.**

Together they cut the cold experts per layer from 39–48 to 28 at the same peak (15.92 GiB).
Logs: `ours16f16-mc2048.txt` (the defaults), plus `ours16f16-b{512,1024,2048}.txt` and
`-mc1024` (MoE sub-chunk 512 / 1024: smaller is slower for prefill, same decode). llama.cpp
columns are unchanged: the best config that fits under our peak.

| B | decode ours | decode llama.cpp CUDA | ratio | prefill ours | prefill llama.cpp CUDA | ratio |
|---|---|---|---|---|---|---|
| 1 | **134** | 95 | 1.41× | **1446** | 148 | 9.8× |
| 8 | **269** | 225 | 1.20× | **3983** | 1727 | 2.31× |
| 16 | **314** | 282 | 1.11× | **4811** | 2756 | 1.75× |
| 32 | **518** | 147 | 3.5× | **4855** | 3246 | 1.50× |
| 64 | **797** | 237 | 3.4× | **4926** | 3364 | 1.46× |
| best over B | **807** | 282 | **2.9×** | **4926** | 3364 | **1.46×** |

A single 491-token prompt (`vulkan-llm-run --bench 5`, ctx 4096, 18 cold) runs at
**3298 tok/s** (llama.cpp pp512 ≈ 1670 even at ncmoe 10, which doesn't fit), and decode right
after it at 165 tok/s.

We now win every row, including B=8–16 decode, which was a tie. Prefill is ≥ 1.5× except at
B=64 (1.46×). The original sweep follows.

---

## First sweep (f32 KV, 512-row scratch)

RTX 4090, i9-14900KF (8P + 16E), PCIe 4.0 x16, Windows. Every run uses
`llama-batched-bench`-style settings: npp 128, ntg 128, B = 1/8/16/32/64, and a context
sized for 64 sequences (llama.cpp `-c 16640`; ours 64 × 257 rows).

**Fairness rule.** A config counts only if its peak GPU memory, measured with nvidia-smi
over the idle baseline, is no more than ours (15.91–15.96 GiB). llama.cpp has no VRAM cap,
so its knob is `-ncmoe` (expert layers kept on the CPU). llama.cpp's KV cache is f16 and
ours is f32 (3 GiB at 64 sequences), so the KV handicap is ours.

Logs: `<build>-ncmoe<N>-<tag>.txt` (llama.cpp CUDA build from Blossom's runtime; Vulkan
official b12032 release, same commit) and `ours16[-b<chunk>].txt` (`vulkan-llm-batched
--vram-budget 16G [--batch N]`). Script: `sweep.ps1`.

## Peak VRAM (GiB over baseline)

| Config | Peak | Fits? |
|---|---|---|
| ours, chunk 512 / 1024 / 2048 | 15.96 / 15.95 / 15.91 | reference |
| CUDA ncmoe 10 / 11 / 12 / 13 (ub 512) | 17.38 / 17.07 / 16.70 / 16.39 | no |
| CUDA ncmoe 14 (ub 512; threads 8/16/24/32) | 16.06–16.08 | ~ (+0.1, counted anyway) |
| CUDA ncmoe 15 (ub 512) | 15.71 | yes |
| CUDA ncmoe 14 ub 1024 / ub 2048 | 16.43 / 17.12 | no |
| CUDA ncmoe 16 ub 1024 | 15.74 | yes |
| CUDA ncmoe 18 / 19 ub 2048 | 15.75 / 15.45 | yes |
| Vulkan ncmoe 10 | 17.00 | no |
| Vulkan ncmoe 14 / 15 | 15.69 / 15.32 | yes |

## Decode (S_TG, tokens/s)

| B | ours (chunk 512) | best llama.cpp CUDA that fits | best llama.cpp Vulkan that fits | ours / CUDA |
|---|---|---|---|---|
| 1 | **132** | 95 (ncmoe 14) | 46 (ncmoe 14) | 1.39× |
| 8 | **240** | 225 (ncmoe 14) | 186 (ncmoe 14) | 1.07× |
| 16 | 279 | **282** (ncmoe 14) | 232 (ncmoe 14) | 0.99× |
| 32 | **430** | 147 (ncmoe 14, t16) | 83 (ncmoe 14) | 2.9× |
| 64 | **620** | 237 (ncmoe 14, t16) | 140 (ncmoe 14) | 2.6× |
| best over B | **620** | 282 | 232 | **2.2×** |

The decode rows above come from our 64-sequence run (39 of 128 experts per layer cold). With
a 32-sequence KV (27 cold), our B=32 decode is 512.

## Prefill (S_PP, tokens/s)

| B | ours: chunk 512 / 1024 / 2048 | best llama.cpp CUDA that fits | ours (best) / CUDA |
|---|---|---|---|
| 1 | **1173** / 1035 / 781 | 148 (ncmoe 15) | 7.9× |
| 8 | 1870 / **3169** / 2874 | 1727 (ncmoe 16 ub 1024) | 1.83× |
| 16 | 1834 / 3005 / **3631** | 2756 (ncmoe 18 ub 2048) | 1.32× |
| 32 | 1911 / 3310 / **4159** | 3246 (ncmoe 18 ub 2048) | 1.28× |
| 64 | 1961 / 3489 / **4512** | 3364 (ncmoe 19 ub 2048) | 1.34× |

The llama.cpp Vulkan build fits only at ncmoe ≥ 14, where its prefill is ≤ 780 tok/s.

A single 491-token prompt (`vulkan-llm-run --bench 5`, ctx 4096) runs at 3028 tok/s. llama.cpp
cannot use a ubatch larger than the prompt, and its pp512 at the cap was ≈ 1670 even at ncmoe
10, which doesn't fit.

## Reading

- **Decode:** we win from B=1 and at B ≥ 32 (where llama.cpp's CPU experts become the
  bottleneck), tie at B=8–16, and beat llama.cpp's best decode at any batch size by 2.2×.
  M13's decode target (≥ 1.3× the best batched decode) is met.
- **Prefill:** we win everywhere, but against llama.cpp's ub 2048 (which, like our chunked
  copies, amortizes moving CPU-held experts to the GPU over 2048 tokens) only by 1.28–1.34×
  at B ≥ 16. M13's ≥ 1.5× prefill target holds for single prompts and B ≤ 8, not yet for
  large multi-prompt prefill.
- Both sides trade decode for prefill through the chunk / ubatch size (bigger chunks need
  more scratch, so we keep more experts cold).
- Levers that move the prefill gap: f16 KV (frees 1.5 GiB, so ~11 more resident experts
  per layer at 64 sequences) and a chunk size picked per call instead of per session.
