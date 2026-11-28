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
