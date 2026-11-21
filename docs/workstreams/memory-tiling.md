# Workstream 2: Parameterizing cache and memory tiling

Back: [.task.md](../../.task.md)

## Goals

The **largest architectural gap** is not ALU—it is **how much reuse fits in L2/L3 vs LDS (shared memory)** and how workgroups map to memory controllers.

## Tasks

1. **Central tuning struct (host + push constants or specialization constants)**
   - `WORKGROUP_X`, `WORKGROUP_Y`, `TILE_M`, `TILE_N`, `TILE_K`
   - `LDS_BYTES_A`, `LDS_BYTES_B`, `LDS_BYTES_ACC` (or single pooled LDS budget)
   - `K_UNROLL`, `VECTOR_WIDTH` (e.g., `vec4`/`f16vec2` for FP16 KV)
   - `ATTN_BLOCK_Q`, `ATTN_BLOCK_KV`, `SOFTMAX_SUBGROUP_TILE`

2. **Validation layer**
   - At pipeline creation: `vkGetPhysicalDeviceProperties` → `maxComputeWorkGroupCount/Size`, `maxComputeSharedMemorySize`.
   - Reject or auto-shrink tiles that exceed **per-stage shared memory** on either vendor (store limits in a small JSON/profile per GPU).

3. **4090-specific profiling → AMD hypotheses**
   - On 4090: sweep tile sizes; record **occupancy**, **L2 hit rate** (via Nsight Compute), and kernel time.
   - Record **which tile won** and **whether bound by memory or math** (roofline).
   - On AMD: repeat sweep with **same SPIR-V**, different constants; expect winners to shift toward LDS/Infinity Cache-friendly shapes.

4. **Infinity Cache / LDS mindset**
   - NVIDIA: large L2 can forgive suboptimal LDS usage.
   - AMD: **explicit LDS staging** for GEMM and attention often matters more; parameterization avoids rewriting kernel structure—only constants and optional unroll spec constants change.

## Deliverable

[configs/tuning_profiles.yaml](../../configs/tuning_profiles.yaml):

- `rtx4090_restricted_8gb`, `rtx4090_restricted_16gb`, `rtx4090_full`
- Placeholder entries `w7800`, `w7900` filled after hardware arrives

## Related

- Subgroup width locked at 32: [subgroup-wave32.md](subgroup-wave32.md)
- Roofline and kernel sweeps: [../profiling.md](../profiling.md)