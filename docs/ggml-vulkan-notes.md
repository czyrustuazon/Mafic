# Workstream 4: llama.cpp Vulkan (`ggml-vulkan`) — notes & gap analysis

Back: [.task.md](../.task.md)

Living document: fill in call graph and allocation table as you read upstream sources.

## Goals

Use **llama.cpp** as a reference implementation for buffer lifecycle, dispatch patterns, and SPIR-V integration—then decide where the Rust residency planner **beats** llama.cpp's partial offload (`-ngl`, `-ot`, op offload of CPU-resident weights for large batches).

## Source map

| Area | Location (upstream) |
|------|---------------------|
| Vulkan backend | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` |
| Shaders | Related `.comp` / generated SPIR-V in same tree |
| Flow | Graph build → tensor ops → pipeline lookup → descriptor sets → `vkCmdDispatch` |

## Reading checklist

- [ ] How are **weights vs activations** allocated (host-visible vs device-local)?
- [ ] **Suballocation** (one big buffer) vs per-tensor buffers?
- [ ] How are **shader variants** chosen (FP16, quant types, matrix shapes)?
- [ ] Where does synchronization happen relative to **batch vs single-token** decode?
- [ ] How does **partial offload** work (`-ngl`, `-ot` / `--override-tensor`, op offload for large batches)? This is the real M13 baseline.
- [ ] Which shader variants use `GL_KHR_cooperative_matrix` / `GL_NV_cooperative_matrix2` / integer dot product, and how are they selected?

## 4090 profiling session (stock llama.cpp Vulkan)

- [ ] Build with Vulkan backend; fixed prompt/decode benchmark
- [ ] Nsight Systems: CPU threads, `vkQueueSubmit`, PCIe transfers
- [ ] Nsight Compute / RenderDoc: hottest dispatches (`mul_mat`, softmax, rope)

Details: [profiling.md](profiling.md)

## Call graph (sketch)

```
(TODO after read-through)
  ggml_backend_vk_*
    → buffer alloc / map
    → ggml_vk_dispatch_*
    → vkQueueSubmit
```

## Allocation table (sketch)

| Tensor kind | Buffer type | Suballoc? | Notes |
|-------------|-------------|-----------|-------|
| Weights | TBD | TBD | |
| Activations | TBD | TBD | |
| KV cache | TBD | TBD | |

## Gap analysis: ggml vs this project

| Topic | ggml-vulkan (observed) | This project (intent) |
|-------|------------------------|------------------------|
| VRAM oversubscription | TBD (static `-ngl` layer split + CPU compute) | Artificial cap + cost-model residency + streaming on 4090 |
| Host pinning | TBD | Pinned host ring for streaming |
| Queues | TBD | Separate copy vs compute where useful |
| KV / layer prefetch | TBD | Proactive prefetch ahead of compute fence |

**Improvement candidates (track in [.task.md](../.task.md) success criteria):**

- Proactive KV block prefetch
- Pinned host ring buffers
- Copy queue vs compute queue overlap

## License / strategy

Notes only unless you explicitly fork or vendor llama.cpp. SPIR-V and orchestrator design should be informed by ggml, not necessarily a fork.

## Related

- Paging orchestrator: [workstreams/memory-orchestration.md](workstreams/memory-orchestration.md)
- Tile tuning: [workstreams/memory-tiling.md](workstreams/memory-tiling.md)