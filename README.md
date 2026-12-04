# vulkan-llm

Standalone Vulkan + SPIR-V LLM inference runtime (Rust). See [VISION.md](VISION.md) and [docs/PLAN.md](docs/PLAN.md).

## Reproduce the benchmarks

`repro/run.sh --models <dir>` (Linux) or `repro\run.ps1 --models <dir>` (Windows) builds,
tests, verifies and benchmarks against the expected bands. See [repro/README.md](repro/README.md).

## M1 smoke

**Prerequisites:** NVIDIA (or other) driver with **Vulkan 1.3+**. Rust 1.77+. LunarG Vulkan SDK recommended now (validation layers) and **required from M3** (`glslc` for GLSL kernels).

```powershell
cd c:\Users\Zepse\Documents\vulkan-llm-project
cargo run -p vulkan-llm-runtime --bin vulkan-llm-smoke
```

Success: `samples_ok: true`, `first_values: [4.0, 4.0, 4.0, 4.0]`.

**AMD / dual GPU:** `VULKAN_LLM_PREFER_VENDOR=amd` — see [docs/testing-amd.md](docs/testing-amd.md).

## Workspace

| Crate | Role |
|-------|------|
| `vulkan-llm-runtime` | Vulkan device + harness (**M1**) |
| `vulkan-llm-tune` | Autotune CLI stub (**M4a**) |
| `vulkan-llm-graph` | Graph executor stub (**M7**) |
| `vulkan-llm-kernels` | Kernels stub (**M6**) |
| `vulkan-llm-gguf` | GGUF stub (**M8**) |
| `vulkan-llm-serve` | OpenAI-compatible server (**M14**) |
| `vulkan-llm-repro` | Repro bundle runner (**M15**) |

## Handoff

Next session: [docs/HANDOFF.md](docs/HANDOFF.md).