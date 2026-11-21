# Workstream 1: Subgroup size and Wave32 parity

Back: [.task.md](../../.task.md)

## Goals

- All hot paths (GEMM tiles, softmax blocks, Flash-Attention-style online softmax + KV blocks) use **subgroup operations** sized for **32 lanes**.
- Build and CI on 4090 enforce subgroup assumptions so SPIR-V does not silently depend on 64-wide behavior.

## Tasks

1. **Capability probe at init**
   - Query `VkPhysicalDeviceSubgroupProperties` / `VK_KHR_shader_subgroup` features.
   - Log: `subgroupSize`, supported ops (`ballot`, `shuffle`, `quad`, etc.), and **requiredSubgroupSize** support if using `VK_EXT_subgroup_size_control`.
   - Fail fast or degrade to scalar fallbacks only for dev—not for production matmul/attention.

2. **Shader conventions**
   - Document: all `subgroup*` builtins and reductions assume **32**.
   - Create every subgroup-using pipeline with `requiredSubgroupSize = 32` (Vulkan 1.3 `subgroupSizeControl`, plus `computeFullSubgroups` when the workgroup size is a multiple of 32). Don't rely on the device default: AMD reports 64.
   - Debug builds: assert `gl_SubgroupSize == 32` in-shader.
   - Matrix multiply: map one output tile row/column cooperative strategy to **one warp/wave** (e.g., 8×4 or 4×8 register blocking with subgroup shuffles for partial sums).

3. **Parity checklist before AMD card**
   - [ ] No hardcoded `64` for lane indexing or shared-memory bank conflict assumptions tied to 64.
   - [ ] Unit tests: small deterministic tensors; compare vs CPU reference or cuBLAS/oneDNN only on 4090 for regression—not as ship path.
   - [ ] Record `spv_hash` per kernel variant in the autotune DB; save `spirv-dis` output to `shaders/spv/` (gitignored scratch) when diffing driver behavior.

## Notes

RDNA3 can execute Wave64 in some modes, but **LLM inference stacks increasingly standardize on Wave32** for register pressure and similarity to CUDA warp-32. Designing on the 4090 is deliberate **behavioral alignment**, not an accident. When the Radeon arrives, first pass is **run the same SPIR-V** and compare; only second pass considers Wave64 variants for specific kernels (large head-dim attention, etc.).

## Related

- Tiling constants that interact with subgroup layout: [memory-tiling.md](memory-tiling.md)
- Profiling warp/subgroup efficiency: [../profiling.md](../profiling.md)