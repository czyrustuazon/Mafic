# Profiling results log

Procedure and bottleneck guide: [docs/profiling.md](../docs/profiling.md)

## Template

| Date | GPU | Model | VRAM cap (GB) | Phase | Kernel / region | Profile (autotune id) | Tokens/s | Bottleneck | Next lever |
|------|-----|-------|---------------|-------|-----------------|----------------------|----------|------------|------------|
| | rtx4090 | | full / 16 / 8 | prefill / decode | | db:gemm_q4_... | | memory / math / submit / paging | |

**Wedge headline (M13):** dedicated row — model + cap + tokens/s vs llama.cpp Vulkan + optional CUDA.

## Entries

_(Add rows below as you run experiments.)_