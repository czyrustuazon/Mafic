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