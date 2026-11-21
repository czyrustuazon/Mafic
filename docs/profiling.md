# Profiling Vulkan compute bottlenecks (4090 now; AMD later)

Back: [.task.md](../.task.md)

## Goals

Establish a **repeatable profiling playbook** so optimizations are evidence-based, comparable across GPUs, and tied to LLM phases (prefill vs decode).

Log every run in [profiling/RESULTS.md](../profiling/RESULTS.md).

## Tooling matrix

| Tool | Platform | Best for |
|------|----------|----------|
| **Nsight Systems** | NVIDIA | CPU↔GPU timeline, PCIe, `vkQueueSubmit` gaps, overlap copy vs compute |
| **Nsight Compute** | NVIDIA | Per-kernel: memory throughput, occupancy, warp stall reasons (memory vs pipe) |
| **RenderDoc** | Both | Capture frame; inspect dispatch, descriptors, buffer sizes; shader disasm |
| **Radeon GPU Profiler (RGP)** | AMD (later) | Wave occupancy, LDS limits, barrier cost on RDNA3 |
| **Timestamp queries** (`vkCmdWriteTimestamp2`) | Both | Built-in kernel timers for harness + autotune (M3) |
| **VK_KHR_performance_query** | Both (driver-dependent) | Optional hardware counters; not required for autotune |

## Profiling procedure (per kernel or per decode step)

1. **Define scenarios**
   - Prefill: long prompt, measure matmul-bound phase.
   - Decode: single-token steps, measure memory latency + small GEMMs + attention.

2. **System-level capture**
   - Record 10–30 s; mark regions with `VK_EXT_debug_utils` labels: `load_weights`, `prefill`, `decode_loop`.
   - Check: Is the GPU idle while the residency planner decides eviction? Is the transfer queue underused?

3. **Kernel-level (top 3 dispatches by time)**
   - Achieved **DRAM/L2 bandwidth** vs peak (roofline).
   - **Occupancy** and **register/shared mem** tradeoffs.
   - Stall counters: **memory throttle**, **barrier**, **pipe idle**.

4. **Subgroup/warp efficiency**
   - Lane utilization (avoid divergent branches in softmax over sequence tail).
   - Confirm subgroup shuffles are used instead of shared-memory round-trips where possible.

5. **Document results**
   - One row per experiment in [profiling/RESULTS.md](../profiling/RESULTS.md): date, GPU, model, cap GB, kernel, tile config, tokens/s, bottleneck class.

## Bottleneck cheat sheet (LLM Vulkan)

- **Matmul/GEMM slow, low occupancy** → tile too large for registers/LDS; shrink tile or reduce unroll. See [workstreams/memory-tiling.md](workstreams/memory-tiling.md).
- **High bandwidth, low SOL** → coalescing, alignment, or vector loads; check `vec4`/`16B` alignment of buffer offsets.
- **Decode slow, tiny dispatches** → CPU submission overhead; batch graphs, secondary CBs, or fewer descriptors via bindless (later).
- **Paging spikes** → eviction too late; prefetch next layer/KV block on copy queue with fence ahead of compute. See [workstreams/memory-orchestration.md](workstreams/memory-orchestration.md).
- **Attention bound** → block size `Q`/`KV` mismatch with cache; tune Flash-Attention-style block constants in memory tiling.

## AMD bring-up (when hardware arrives)

- Re-run **same scenarios** and **same SPIR-V**; compare tokens/s and bottleneck class.
- First tuning knob: **autotune DB** row for device; fallback YAML only if stale/missing. See [strategy/autotuning.md](strategy/autotuning.md).
- File driver/shader issues with captured minimal SPIR-V + RenderDoc capture.

## Related workstreams

- [subgroup-wave32.md](workstreams/subgroup-wave32.md)
- [memory-tiling.md](workstreams/memory-tiling.md)
- [memory-orchestration.md](workstreams/memory-orchestration.md)
- [ggml-vulkan-notes.md](ggml-vulkan-notes.md)