# Profiling results log

Procedure and bottleneck guide: [docs/profiling.md](../docs/profiling.md)

## Template

| Date | GPU | Model | VRAM cap (GB) | Phase | Kernel / region | Profile (autotune id) | Tokens/s | Bottleneck | Next lever |
|------|-----|-------|---------------|-------|-----------------|----------------------|----------|------------|------------|
| | rtx4090 | | full / 16 / 8 | prefill / decode | | db:gemm_q4_... | | memory / math / submit / paging | |

**Wedge headline (M13):** dedicated row — model + cap + tokens/s vs llama.cpp Vulkan + optional CUDA.

## Entries

_(Add rows below as you run experiments.)_

| Date | GPU | Model | VRAM cap (GB) | Phase | Kernel / region | Profile (autotune id) | Tokens/s | Bottleneck | Next lever |
|------|-----|-------|---------------|-------|-----------------|----------------------|----------|------------|------------|
| 2026-11-27 | radeon-680m (iGPU, UMA) | — | n/a | M3 | `subgroup_reduce` f32, n=4M (16 MiB), wg 64/128/256/512/1024, sg=32 pinned | spv 1b3ae76e | — | memory: median 232–278 µs ≈ 60–72 GB/s (wg 256 best) | baseline for M4 GEMV bandwidth target on this box |
| 2026-11-27 | rtx4090 (driver 610.60, PCIe 4.0 x16) | — | n/a | M3 re-run | `subgroup_reduce` f32, n=4M, wg 64/256/1024, sg=32 pinned, validation clean | spv 1b3ae76e | — | PCIe-bound: `HostBuffer` sits in system RAM, so the shader reads over the bus; median 2.5 ms (wg 64/256) / 0.70 ms (wg 1024) ≈ 7–24 GB/s | device-local buffers + staging before any 4090 kernel timing (M4) |
| 2026-11-27 | rtx4090 (driver 610.60, PCIe 4.0 x16) | — | n/a | M2b | `vulkan-llm-pcie` 256 MiB pinned copies: **transfer queue H2D 23.5 / D2H 25.8 GB/s**; compute queue H2D 8.1 / D2H 6.1 GB/s; at 1 GiB, transfer-queue D2H falls to 14.9 GB/s | — | — | PCIe: copy engine ≈ link rate; compute-queue copies ~3× slower | M12 prefetch on the dedicated transfer queue only; napkin model uses ~23.5 GB/s H2D |
| 2026-11-28 | rtx4090 (llama.cpp **CUDA**, Blossom build) | Qwen3-Coder-30B-A3B Q4_K_M (17.28 GiB) | full | prefill / decode | llama-bench pp512 / tg128, `-ngl 99 -ncmoe 0` | — | **pp 9613 / tg 252** (batched-bench B=1/8/16/32 decode: 239 / 885 / 1271 / 1871 t/s) | GPU (ceiling reference) | — |
| 2026-11-28 | rtx4090 (llama.cpp **CUDA**) | Qwen3-Coder-30B-A3B Q4_K_M | sweep | prefill / decode | `-ncmoe` 4 / 7 / 10 / 14 / 48 → peak VRAM 17.6 / 16.5 / 15.5 / 14.2 GB (incl. ~0.7 GB desktop) / — | — | pp 3044 / 1987 / 1670 / 1218–1272 / 437; tg 172 / 141 / 122 / 102–103 / 39 | CPU expert compute + DRAM | each expert layer moved to CPU costs ~345 MiB of VRAM |
| 2026-11-28 | rtx4090 (llama.cpp **CUDA**) | Qwen3-Coder-30B-A3B Q4_K_M | **16** (`-ncmoe 10`) | decode (batched) | llama-batched-bench pp128/tg128, B=1/8/16/32 | — | **TG 109 / 289 / 353 / 171 t/s** (B=32 collapses); PP ~1.4–1.6k t/s | CPU experts saturate at B≥16 | **M13 target**: batched decode + prefill under 16 GB |

### M2b napkin model — Qwen3-30B-A3B Q4_K_M under a 16 GB cap (2026-11-28)

Inputs: PCIe H2D 23.5 GB/s (copy engine, `vulkan-llm-pcie`); expert layer ≈ 345 MiB (128 experts → ~2.7 MiB/expert); 16 GB cap ⇒ ~10 of 48 expert layers (~3.4 GiB) off-GPU; top-8 of 128 experts per token per layer.

| Scenario | Bytes to stream per step | PCIe time | Our ceiling (rough) | llama.cpp best at cap | Verdict |
|----------|--------------------------|-----------|---------------------|-----------------------|---------|
| Decode B=1 | 8 experts × 10 layers ≈ 216 MiB (no cache) | ~9.6 ms | ~80–100 t/s (worse than CPU without an expert cache; with a hot-expert cache, more) | 109 t/s | **Not the headline.** Report it, don't lead with it |
| Decode B=32 | ~87% of experts touched/layer ≈ 3.0 GiB | ~135 ms | ~235 t/s, more with a VRAM expert cache and overlap | 171 t/s (353 at B=16) | **Win likely** (1.4×+ vs B=32; must also beat the B=16 peak) |
| Prefill 512 | all off-GPU experts ≈ 3.4 GiB, once per ubatch | ~155 ms (overlappable with ~55 ms GPU compute) | ~3.3k t/s | 1670 t/s | **Win likely (~2×)** |

Caveats: the baseline is llama.cpp **CUDA**; the Vulkan llama.cpp numbers (the like-for-like baseline) are still to run. Expert sizes are inferred from the VRAM deltas, not read from the GGUF.
| 2026-11-28 | rtx4090 | Qwen3-30B-A3B shapes (synthetic data) | full | decode | M4 `gemv_f16`/`gemv_f32` (wg128 r2), device-local, weights rotated over ≥256 MiB of copies (DRAM, not L2) | spv gemv_f16 2314efef / gemv_f32 c22aeac1 | — | **f16 lm_head 151936×2048: 642 µs = 970 GB/s (~96% of 1008 GB/s peak)**; f16 attn_q 4096×2048: 19.8 µs = 848 GB/s; small shapes latency-bound (router 128×2048: 3.7 µs, expert 768×2048: 6.4 µs). f32 lm_head only 466 GB/s (1.24 GB buffer; not investigated) | memory (big) / launch latency (small) | batch experts and small GEMVs into fewer dispatches (M6/M7); look into the f32 lm_head dip |
| 2026-11-28 | rtx4090 | Qwen3-30B-A3B shapes, M=512 | full | prefill | M4 `gemm_f16`/`gemm_f32` scalar FP32 FMA, default tile 64×64×16 t4×4 | spv gemm_f16 35360219 / gemm_f32 64cd0ae3 | — | 12–14 TFLOP/s on large shapes (~17% of ~82 TFLOP/s FP32 peak); tile 64×64×8 → **21.4 TFLOP/s** attn_q, 15.8 ffn_down. Small N (router 128, kv 512) ~170–290 µs: too few workgroups | math + shared-memory bank conflicts (K-major tile stores) | M4a sweep; pad shared tiles, vector loads, split-K for small N; coopmat variant (Phase 5.1) |
| 2026-11-28 | rtx4090 | Qwen3-30B-A3B shapes, M=512 / M=1 | full | prefill / decode | **M4a autotune** `vulkan-llm-tune --grid small` (GEMV 20 configs, GEMM 142; 10 warm-up + 100 timed, median), all configs CPU-checked, 0 failed; re-run reproduces winners within 0.5% | db: profiles/autotune/nvidia-geforce-rtx-4090-2684.json | — | GEMM tuned vs default tile: attn_q 455→310 µs (**27.7 TFLOP/s**, 128×128×8 t8×2, 1.47×), router 205→83 µs (2.46×, 32×32×8 t2×2), kv 205→109 µs (1.87×), expert up 205→135 µs (1.52×), attn_out 1.19×, expert down 1.17×. GEMV ≤1.26× (already 850–980 GB/s; f32 lm_head 979 GB/s with proper warm-up) | GEMM: math + shared-memory; still ~34% of FP32 peak | M4b loader; then padded shared tiles / vector loads / split-K, and coopmat (Phase 5.1) |
