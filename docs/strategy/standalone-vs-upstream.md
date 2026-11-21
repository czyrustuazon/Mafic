# Standalone (solo) vs upstream ggml

Back: [VISION.md](../../VISION.md)

## Decision (locked)

**Standalone runtime.** Solo execution to fulfill your vision; **not** upstream-first ggml contribution.

## What ggml is (reference only)

Tensor graph + multi-backend inference library inside llama.cpp. Your project **competes in the same problem space** (GGUF inference on GPU) but **owns the full stack**.

## Why solo standalone fits your goals

| Goal | Upstream ggml | Standalone |
|------|---------------|------------|
| Control paging/residency API | Negotiate with maintainers | You design graph + memory as one system |
| Narrative vs CUDA monopoly | “Patch to llama.cpp” | **Named runtime** with wedge benchmarks |
| Autotune + profile DB | Foreign to upstream culture | Core product primitive |
| Speed of controversial changes | PR latency | Ship when tests pass |

## How you still use ggml without being upstream

1. **Benchmark opponent** — same model, same 4090, llama.cpp Vulkan numbers in RESULTS.
2. **RE source** — [ggml-vulkan-notes.md](../ggml-vulkan-notes.md), not vendored fork (unless license forces).
3. **Correctness oracle** — short prompts: compare tokens to llama.cpp on CPU/Vulkan.
4. **Shader ideas** — study `.comp` patterns; implement clean-room in your SPIR-V with your autotune grids.

## Taking pie (not fantasy “kill”)

| From | How |
|------|-----|
| CUDA default | Users who need **no CUDA install** or **AMD hardware** |
| llama.cpp Vulkan | Users who need **better under VRAM cap** (M13) |
| Cloud story | Later: “mixed GPU fleet” ops (out of scope until M14+) |

## Costs you accept

- GGUF loader, graph, quants — **you build or port** subset.
- Community — grow by **repro benches** and Discord/GitHub issues, not llama.cpp megaphone.
- Duplication — acceptable; **differentiator is residency + autotune discipline**, not another thin Vulkan backend.

## When to reconsider upstream (trigger list)

Only if **both**:

- Your paging design stabilizes and is **clearly generic**, and
- Maintainers invite a backend hook you can live with.

Until then: standalone.