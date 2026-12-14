# Mafic: technical overview

The engineering details that used to live in the README. For the why, see the
[README](../README.md) and [VISION.md](../VISION.md). For the roadmap, see [PLAN.md](PLAN.md).

## What it is

A standalone LLM inference runtime written in Rust. GPU work is Vulkan compute with SPIR-V
shaders (GLSL compiled by `glslc` at build time), so the same binary runs on any GPU with a
Vulkan 1.3 driver. It reads GGUF models and exposes an OpenAI-compatible HTTP API. It does not
depend on ggml or llama.cpp; those are used only as reference and benchmark targets.

Key pieces:

- **Residency planner + PCIe streaming.** Under a VRAM budget, the planner keeps hot MoE experts
  in VRAM and leaves cold ones in pinned host memory, read in place or copied on the dedicated
  transfer queue overlapped with compute. Expert placement is rebalanced from observed routing.
- **Autotuned kernels.** `mafic-tune` measures kernel configs per device and writes
  `profiles/autotune/<device-slug>.json`. Rows are keyed by vendor, device and driver version,
  and stale rows are dropped.
- **Batched decode.** Continuous batching across sequences, with split-K tensor-core GEMMs for
  small batches and per-row GEMVs below 4 rows.
- **Correctness checks.** An f64 CPU reference for every op and for whole-model forward passes,
  plus parity runs against llama.cpp (`parity/`).

## Supported today

| | |
|---|---|
| Architectures | `qwen3` (dense), `qwen3moe` |
| Tensor types | F32, Q4_K, Q6_K (e.g. `Q4_K_M` GGUFs) |
| Validated models | Qwen3-8B Q4_K_M, Qwen3-Coder-30B-A3B-Instruct Q4_K_M |
| Validated GPUs | RTX 4090 (Windows 11). AMD Radeon 680M partially; more AMD/Intel cards in progress (M16) |

## Workspace

| Crate | Role |
|-------|------|
| `mafic-runtime` | Vulkan device, memory accounting, command recording, shaders |
| `mafic-kernels` | Compute ops (GEMV/GEMM, attention, norms, RoPE, MoE) and their CPU references |
| `mafic-graph` | Model loading, residency planning, sessions; `run`, `batched`, `parity` tools |
| `mafic-gguf` | GGUF reader and BPE tokenizer |
| `mafic-tune` | Kernel autotuner |
| `mafic-serve` | OpenAI-compatible server with streaming and continuous batching |
| `mafic-repro` | Reproducible benchmark runner |

## Tools

After `cargo build --release --workspace`, in `target/release/`:

```text
mafic-smoke                                   # minimal Vulkan check
mafic-run      --model <gguf> --prompt "..." [-n 64] [--chat] [--vram-budget 16G]
mafic-serve    --model <gguf> [--port 8080] [--parallel 4] [--ctx 4096] [--vram-budget 16G]
mafic-batched  --model <gguf> --npp 128 --ntg 128 --npl 1,8,16,32 [--verify]
mafic-tokenize <gguf> "<text>"
mafic-gguf-dump <gguf>
mafic-roofline                                # memory/compute peaks for this device
mafic-tune     --kernel all --grid small      # autotune this device
mafic-dossier                                 # device capability report
```

`cargo test --release --workspace` runs the GPU-vs-CPU-reference test suite.

## Environment variables

| Variable | Effect |
|---|---|
| `VULKAN_SDK` | Where the build looks for `glslc` |
| `MAFIC_PREFER_VENDOR` | Pick a GPU on multi-GPU systems: `amd`, `nvidia`, `intel` (or a PCI vendor id) |
| `MAFIC_VRAM_BUDGET` | VRAM budget, e.g. `16G` (default: what the driver reports as available) |

## Benchmarks

`repro/run.sh --models <dir>` (Linux) or `.\repro\run.ps1 --models <dir>` (Windows) builds,
tests, verifies batched correctness and benchmarks against recorded bands. Details, model
hashes and the RTX 4090 bands are in [repro/README.md](../repro/README.md). The comparison
against llama.cpp CUDA at a matched 16 GiB VRAM peak is in
[profiling/m13-sweep/README.md](../profiling/m13-sweep/README.md).

## Other docs

- [PLAN.md](PLAN.md): milestones and roadmap
- [devlog.md](devlog.md): development log, current status and per-milestone engineering notes
- [testing-amd.md](testing-amd.md): bringing up a new (AMD/Intel) GPU
- [profiling.md](profiling.md): profiling workflow
- [ggml-vulkan-notes.md](ggml-vulkan-notes.md): notes on the ggml Vulkan backend
