# Workstream: Memory residency & PCIe orchestration (Rust)

Back: [.task.md](../../.task.md) · [PLAN.md](../PLAN.md)

> **Note:** Supersedes the earlier Go/CGO sketch. Long-term runtime is **Rust** ([VISION.md](../../VISION.md)).

## Goals

Integrate **VRAM budgeting**, **block residency**, and **PCIe streaming** into the graph executor—not a sidecar process.

## Tasks

1. **Rust runtime layer**
   - `ash` + `gpu-allocator` (or custom): device, queues (compute + **dedicated transfer family**), buffers, timeline semaphores.
   - APIs: `alloc_device`, `alloc_staging`, `submit_copy`, `submit_compute`, `wait`.

2. **Residency planner**
   - Weight / KV / activation **blocks** (64–256 MB).
   - Budget from profile or env: `VRAM_BUDGET_BYTES`.
   - Evict to pinned host; LRU or **lookahead** (prefetch layer *N+1* while computing *N*).

3. **4090 stress mode**
   - Cap at 8 GB / 16 GB on 24 GB card.
   - Correctness: token stream vs reference under cap.
   - Metrics: H2D/D2H B/s, evictions/s, GPU idle % (see [profiling.md](../profiling.md)).

4. **Autotune interaction**
   - Paging does not tune GPU tiles; but **M13 wedge** runs with **autotuned** kernels ([strategy/autotuning.md](../strategy/autotuning.md)).

## Napkin math (do this before building M11, per M2b)

Per decode step at batch *B*, the non-resident weight bytes *W* must cross PCIe once:

```text
t_stream ≈ W / BW_pcie          (4090 PCIe 4.0 x16: ~25 GB/s practical, measure it)
t_cpu    ≈ W / BW_dram          (llama.cpp -ngl baseline; desktop DDR5 ~60–80 GB/s)
tokens/s ≈ B / max(t_stream, t_gpu_compute)
```

At **B = 1**, streaming loses to CPU offload whenever `BW_dram > BW_pcie`, which is true on most desktops. Streaming wins when *W* is shared across many tokens: **prefill**, **batched / multi-tenant decode**, or MoE where only active experts move. Choose the M13 scenario from this model plus the M2b measurements.

Windows note: WDDM may silently demote device-local allocations to system memory under pressure. Track `VK_EXT_memory_budget` and treat budget overrun as an error during benchmarks.

## Milestones in PLAN

M10 → M11 → M12 → **M13 wedge benchmark**

## Related

- [memory-tiling.md](memory-tiling.md)
- [go-pcie-paging.md](go-pcie-paging.md) (deprecated sketch)