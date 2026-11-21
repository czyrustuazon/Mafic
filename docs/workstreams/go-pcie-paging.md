# Workstream 3: Go-based PCIe memory orchestration (deprecated)

> **Superseded by** [memory-orchestration.md](memory-orchestration.md) (Rust, solo long-term runtime). Kept for historical context only.

Back: [.task.md](../../.task.md)

## Goals

Build and stress-test the **Go memory orchestrator** and **CGO/Vulkan binding layer** on the 4090 today, including **host↔device paging** of tensor blocks across PCIe.

## Tasks

1. **Binding layer**
   - Minimal CGO: instance, device, queues, **VMA or custom allocator**, buffer create/map, command pool/buffer, timeline semaphores/fences.
   - Expose to Go: `AllocDevice`, `AllocHostVisible`, `SubmitCopy`, `Wait`, `Free` with explicit **tensor block handles**.

2. **Orchestrator responsibilities**
   - Layer / KV cache / weight shards as **fixed-size blocks** (e.g., 64–256 MB) with LRU or priority queue for streaming.
   - Track residency budget; on oversubscription, **evict** to pinned host memory and schedule `vkCmdCopyBuffer` (or async D2H/H2D ring).

3. **Artificial VRAM cap on 4090**
   - Do **not** rely on OS limits; enforce in allocator:
     - `VULKAN_VRAM_BUDGET_BYTES=8GiB` or `16GiB` (config flag).
   - Load a model that would need >cap without paging; verify correctness (golden token ids / logits diff) and measure **paging stalls**.

4. **Metrics to export (Prometheus or simple log)**
   - PCIe bytes/sec (H2D vs D2H), evictions/sec, queue depth, GPU idle % during decode, tokens/sec vs resident footprint.

5. **Failure modes to debug on 4090**
   - Double-free of mapped buffers, fence races on streaming prefetch, incorrect block alignment for optimal copy width, fragmentation under cap.

## Notes

Paging logic is **vendor-neutral**. Proving it under an 8–16 GB cap on a 24 GB card simulates **large models on smaller Pro VRAM** or **multi-tenant budgets** before the W7900’s 48 GB simplifies residency. The orchestrator API should stay stable; only default budgets and prefetch heuristics change per [tuning_profiles.yaml](../../configs/tuning_profiles.yaml).

## Related

- VRAM budgets in profiles: [memory-tiling.md](memory-tiling.md)
- PCIe and idle-GPU profiling: [../profiling.md](../profiling.md)
- ggml allocation baseline: [../ggml-vulkan-notes.md](../ggml-vulkan-notes.md)