# Handoff — next session

**Date scaffolded:** 2026-11-20  
**Milestone status:** **M1 closed** (smoke OK on RTX 4090: `subgroup_size=32`, `samples_ok=true`). **Next: M0 leftovers (git init, Vulkan SDK, validation layers) → M2 dossier.**

> Plan reviewed 2026-11-20. See [PLAN.md § Plan review](PLAN.md#plan-review--2026-11-20) for what changed and why.

## What exists now

| Item | Location |
|------|----------|
| Rust workspace | [Cargo.toml](../Cargo.toml), `crates/*` |
| M1 compute smoke | `cargo run -p vulkan-llm-runtime --bin vulkan-llm-smoke` |
| Vector-add shader | [crates/runtime/shaders/vector_add.wgsl](../crates/runtime/shaders/vector_add.wgsl), built by naga in `build.rs` (`vector_add.comp` is an unused GLSL reference) |
| Strategy docs | [VISION.md](../VISION.md), [PLAN.md](PLAN.md), [strategy/](strategy/) |
| Stubs | `tune`, `graph`, `kernels`, `gguf`, `serve` crates |

## Immediate next steps (in order)

### 1. ~~Close M1~~ ✓

Verified output shape:

```text
samples_ok: true
first_values: [4.0, 4.0, 4.0, 4.0]
subgroup_size: 32
```

### 2. M0 leftovers + M1a (~half day) ← **start here**

- [x] `git init` + first commit (PLAN's weekly rhythm assumes git).
- [x] Install LunarG Vulkan SDK 1.4.363.0 (`C:\VulkanSDK\1.4.363.0`, via `winget install KhronosGroup.VulkanSDK`).
- [x] Enable `VK_LAYER_KHRONOS_validation` + debug-utils messenger behind `VULKAN_LLM_VALIDATION=1` ([crates/runtime/src/debug.rs](../crates/runtime/src/debug.rs)). Smoke counts validation warnings/errors (including teardown leak reports) and exits non-zero if any. Falls back with a warning when the layer isn't installed.
- [x] `$env:VULKAN_LLM_VALIDATION=1; cargo run -p vulkan-llm-runtime --bin vulkan-llm-smoke` prints `validation: on, 0 issue(s)` on the RTX 4090 (2026-11-21). **M0/M1a closed; next is M2.**

### 3. M2 — Device dossier (~1 day)

- [ ] Add `vulkan-llm-dossier` bin: `PhysicalDeviceSummary` plus queue families (flag the **dedicated transfer** family), memory heaps/types (device-local + host-visible / ReBAR), `timestampPeriod`, subgroup props incl. `minSubgroupSize` / `maxSubgroupSize` / `requiredSubgroupSizeStages` and supported ops, and support for `shaderFloat16`, 16/8-bit storage, `shaderInt8`, `VK_KHR_cooperative_matrix`, `VK_KHR_shader_integer_dot_product`, `VK_EXT_memory_budget`.
- [ ] Write JSON to `profiles/device/<device>.json` (committed; dossiers are product data).
- [ ] Cross-check against [workstreams/subgroup-wave32.md](workstreams/subgroup-wave32.md) checklist.

**Files to touch:** `crates/runtime/src/device.rs`, new `src/bin/dossier.rs`. Add `serde` + `serde_json` to the workspace.

### 4. M2b — Wedge feasibility (~2 days, can overlap M3)

- [ ] Pinned H2D/D2H bandwidth probe (256 MB copies on the transfer queue) → RESULTS.
- [ ] llama.cpp Vulkan on the 4090 with a model larger than the cap: best `-ngl` (and `-ot` for an MoE) at batch 1, batch 8–32, and prefill → RESULTS.
- [ ] Napkin model (see [memory-orchestration.md](workstreams/memory-orchestration.md#napkin-math-do-this-before-building-m11-per-m2b)) → **pick the M13 scenario** and record it in PLAN.

### 5. M3 — Subgroup-32 reduction + timers (~2–3 days)

- [ ] Switch kernel shaders to GLSL: `build.rs` runs `glslc` from `VULKAN_SDK`, embeds SPIR-V + sha256 (`spv_hash`).
- [ ] Device creation: check device `apiVersion >= 1.3`; enable Vulkan 1.3 features `subgroupSizeControl` + `computeFullSubgroups`.
- [ ] New shader `subgroup_reduce.comp` using `subgroupAdd`; pipeline uses `PipelineShaderStageRequiredSubgroupSizeCreateInfo { required_subgroup_size: 32 }`.
- [ ] GPU timestamp queries (`vkCmdWriteTimestamp2`, scaled by `timestampPeriod`) reported in ns.
- [ ] CPU reference test (`#[cfg(test)]` or integration test).

### 6. M4 + M4a — GEMM/GEMV + autotune (**critical path**)

- [ ] `kernels` crate: FP16/FP32 tiled GEMM **and** a matrix-vector (M=1) kernel; tiles via specialization constants.
- [ ] `tune` crate gets a `[[bin]]`: `cargo run -p vulkan-llm-tune -- --kernel gemm --grid small` → `profiles/autotune/<device>.json`.
- [ ] Loader in `runtime` picks profile by device fingerprint ([strategy/autotuning.md](strategy/autotuning.md)).

Do **not** start GGUF or paging until **M4b** (loader reads autotune DB) works.

### 7. Parallel (low priority until M4)

- [ ] Fill [ggml-vulkan-notes.md](ggml-vulkan-notes.md) while profiling stock llama.cpp Vulkan on 4090 (M2b runs count).
- [ ] One row in [profiling/RESULTS.md](../profiling/RESULTS.md) for M1 wall time (optional).

## Milestone map (reminder)

```text
DONE         → M1 smoke
YOU ARE HERE → M0 leftovers / M1a validation
Next gate    → M2 dossier → M2b wedge feasibility → M3 subgroup reduce + timers → M4 GEMM/GEMV → M4a tune CLI
Critical     → M4b profile loader → M6–M9 decode → M10–M12 residency → M13 VRAM wedge
```

Full checklist: [PLAN.md](PLAN.md#milestone-checklist)

## Known gaps / tech debt

- **Allocation:** raw `vkAllocateMemory` in smoke; introduce `gpu-allocator` at M4+ (final allocator decision at M10).
- **Timestamps:** M1 only has wall clock; timestamp queries land in **M3** (autotune at M4a depends on them).
- **Device setup:** no features/extensions enabled, single queue on the first compute family. M3 enables subgroup size control; M12 needs a second queue on the dedicated transfer family.
- **Smoke resource cleanup:** Vulkan objects leak on early-return error paths (fine for a smoke; use RAII wrappers before M4).
- **Unused dep:** `windows-sys` in `crates/runtime/Cargo.toml` is not referenced; remove when convenient.
- **No CI yet:** add `scripts/check_perf.ps1` when the GEMM golden exists.
- **WGSL vs GLSL:** M1 uses `vector_add.wgsl` (naga). From M3 on, kernels are **GLSL via glslc**: naga can't emit specialization constants, cooperative matrix, or integer dot product.

## Environment

| Var | Purpose |
|-----|---------|
| `VULKAN_SDK` | LunarG SDK path; **required from M3** (`glslc`), recommended now (validation layers) |
| `RUST_LOG` | `info` default on smoke binary (`RUST_LOG=vulkan=debug` shows validation info messages) |
| `VULKAN_LLM_VALIDATION` | `1` enables `VK_LAYER_KHRONOS_validation` + debug-utils messenger (needs the SDK) |
| `VULKAN_LLM_PREFER_VENDOR` | `amd` or `nvidia` when both GPUs are installed; see [testing-amd.md](testing-amd.md) |
| `VULKAN_LLM_DEVICE_INDEX` | Force Vulkan physical device index |

## AMD / Radeon Pro testing

**Same smoke binary, same SPIR-V.** Formal milestone is **M16**, but run smoke on any AMD Vulkan GPU anytime:

```powershell
$env:VULKAN_LLM_PREFER_VENDOR = "amd"
cargo run -p vulkan-llm-runtime --bin vulkan-llm-smoke
```

Expect the smoke to print `subgroup_size: 64` on AMD (driver default); kernels pin 32 from M3. Full checklist: [testing-amd.md](testing-amd.md).

## One-line goal (unchanged)

Solo standalone runtime: **autotuned Vulkan LLM inference** with **PCIe residency wedge**. Dethrone CUDA by winning **under VRAM cap** and **on non-NVIDIA**, not on day-one H100 lore.

## When you sit down next

1. `git init`, install the Vulkan SDK, add validation layers (M0/M1a).  
2. Implement the `dossier` bin (M2); note the 4090's actual subgroup size range and driver version here.  
3. Run the M2b bandwidth probe + llama.cpp partial-offload baseline before committing to the M13 scenario.
