# Vision

## North star

Build a **standalone, cross-vendor LLM inference runtime** (Vulkan + SPIR-V, Rust core) that **takes real share** from CUDA-first stacks by winning on **portability, VRAM efficiency, and deployability**—then closes the performance gap until “default GPU path” no longer means NVIDIA-only.

This is a **solo** project: no upstream-first dependency on ggml/llama.cpp. Use them as **reference and benchmark targets**, ship your own binary and API.

## What “challenge the NVIDIA/CUDA monopoly” means (solo, realistic)

| Monopoly lever | What they have | What you attack |
|----------------|----------------|-----------------|
| Hardware mindshare | “Buy H100/4090 for LLM” | **Strong AMD/Intel story** + same binary on consumer/pro GPUs |
| Software default | PyTorch CUDA, vLLM, TensorRT | **One static runtime**, GGUF in, OpenAI-compatible API out |
| Performance | cuBLASLt, CUDA FMHA, years of tuning | **Autotuned SPIR-V profiles** + **PCIe-aware residency** as unfair advantage under VRAM pressure |
| Ecosystem lock-in | CUDA toolkit, NCCL | **Vulkan everywhere**; optional multi-GPU later without CUDA |

You do **not** “kill CUDA” in year one. You **take pie** in segments CUDA serves poorly:

1. **Oversubscribed VRAM** — models that don’t fit; multi-tenant slices of one GPU.
2. **Non-NVIDIA fleets** — workstations (Radeon Pro), AMD gaming-turned-inference, Intel dGPU/iGPU.
3. **Frictionless deploy** — no CUDA install, reproducible perf from shipped **profile DB**.

CUDA stays default in **max-benchmark H100** land until you are within striking distance on **their** hardware *and* clearly ahead in **your** wedge. Both matter for narrative; wedge comes first for solo bandwidth.

**Second slice (year 2+): GenAI beyond text.** Once the LLM path is public and reproducible, the same runtime takes on vision-language, image generation, speech-to-text, text-to-speech and video. These are the models where people feel CUDA lock-in most, for example image generation on AMD. The bar is to **rival** the CUDA stacks (diffusers/ComfyUI, faster-whisper, llama.cpp `mtmd`): quality parity, ≥ 0.8× on NVIDIA, and wins under a VRAM cap and against ROCm. Plan: [docs/PLAN.md § Phase 6](docs/PLAN.md#phase-6--genai-beyond-text-year-2).

## Product definition

| Piece | Choice |
|-------|--------|
| Core language | **Rust** (device, graph, paging, server in one artifact) |
| GPU IR | **SPIR-V** compute, subgroup **32** |
| API | Library + `serve` binary (OpenAI-compatible HTTP later) |
| Models | **GGUF** first (intersect with market); **safetensors** added for diffusion/audio/video in Phase 6 |
| Differentiator | **Residency planner + PCIe streaming** integrated with graph execution |
| Tuning | **Autotuner from first GEMM** → versioned **profile DB** (not hand-YAML forever) |

## Relationship to ggml / llama.cpp

- **Not upstream.** No waiting on merge, no design by committee.
- **Yes to RE:** [docs/ggml-vulkan-notes.md](docs/ggml-vulkan-notes.md) for dispatch patterns, allocation habits, shader inventory.
- **Win condition vs them:** Same or better **tokens/s** on fixed hardware *and* better **tokens/s per GB VRAM** when capped—measurable, public benches.

## Non-goals (solo scope guard)

- Training, fine-tuning, or CUDA compatibility layers.
- Acting as a PyTorch backend / device (ATen op coverage, autograd). Per-op dispatch would forfeit the whole-graph residency planning that is the wedge. Revisit only post-v1.0 and only as a narrow inference-only integration (PyO3 bindings, or an ExecuTorch/`torch.compile` delegate that hands whole subgraphs to the runtime).
- Winning every MLPerf row in v0.1.
- Multi-GPU NCCL-class collective library before single-GPU decode is excellent.
- Supporting every quant and architecture on day one.

## Success signals (external)

| Stage | Signal |
|-------|--------|
| v0.1 | 7B-class Q4 model, correct decode, competitive tokens/s on **4090** vs llama.cpp Vulkan |
| v0.2 | **8–16 GB VRAM cap** with paging; beat llama.cpp on **throughput under cap** |
| v0.3 | **Affordable AMD and Intel consumer cards** run the same SPIR-V; profile DB picks each card's winners without shader changes (Radeon Pro follows for the R4 headline) |
| v1.0 | Public leaderboard / blog reproducibility; strangers run your binary without CUDA |
| v2.x | Image generation + one more modality match CUDA quality, win under a VRAM cap and beat ROCm on AMD; reproducible GenAI benches |

## Ethics / positioning

Competition is on **open runtimes and hardware choice**, not sabotage. Goal is a **credible alternative** so buyers and developers are not locked to one vendor.

## Roadmap

Execution detail: [docs/PLAN.md](docs/PLAN.md)  
Milestones index: [.task.md](.task.md)