# Handoff — next session

**Date scaffolded:** 2026-11-20  
**Milestone status (2026-11-27):** **M0/M1a, M2, M3 closed on the Radeon 680M iGPU and re-verified on the RTX 4090.** **M2b in progress on the 4090:** PCIe probe done; llama.cpp baseline + napkin model still to do. **M2b is the gate before M4.**

## ▶ Resume here (paused 2026-11-27)

Paused mid-M2b so the 4090 was free for the Dr Light tests. **Once the Dr Light tests are done**, pick up at step 1 below. Nothing from the session was left running.

1. **llama.cpp baseline on Qwen3-Coder-30B-A3B** (the step that was interrupted; no results recorded). Model: `C:\Users\Zepse\Documents\Blossom\Brains\models\coding\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` (17.3 GB, MoE). The only local llama.cpp is a **CUDA** build in `C:\Users\Zepse\Documents\Blossom\Brains\runtime\` (counts as the optional CUDA baseline). Planned command:
   ```bash
   llama-bench.exe -m <model> -ngl 99 -ncmoe 0,14,48 -p 512 -n 128 -r 2 -o md
   ```
   `-ncmoe 0` = fully on GPU (fits in 24 GB), `14` ≈ 16 GB VRAM cap, `48` = all experts on CPU. Then `llama-batched-bench` for batch 8–32 decode. M2b still needs a **Vulkan** llama.cpp build for the like-for-like baseline (get one, e.g. the official release zip).
2. Add RESULTS rows: the 4090 `reduce` + PCIe numbers below, plus the llama.cpp runs.
3. **Plan change you asked for: tests use Qwen 30B.** Not written into PLAN yet. Proposal: Qwen3-30B-A3B (`qwen3moe` arch, Q4_K_M) becomes the M8/M9 end-to-end test model and the M13 wedge model, replacing Llama-3 8B. Qwen3-8B Q4_K_M (dense `qwen3`, same tokenizer + attention, also on disk under `models\conversational\`) is the fast bring-up model. That pulls MoE ops (router top-k, expert-gather GEMV) and QK-norm into M6, and swaps the tokenizer to the Qwen2 BPE pre-tokenizer. The 17.3 GB file won't fit the 680M's ~12 GB host-visible heap, so the 680M uses Qwen3-8B.
4. Napkin model (PCIe ~23.5 GB/s vs CPU-expert offload) → **lock the M13 scenario** in PLAN.

### 4090 numbers from this session (not yet in RESULTS)

- `vulkan-llm-dossier` → [profiles/device/nvidia-geforce-rtx-4090-2684.json](../profiles/device/nvidia-geforce-rtx-4090-2684.json): driver 610.60, API 1.4.341, subgroup 32..=32, ReBAR, 23.6 GiB VRAM, dedicated transfer families. All 13 checks pass.
- `vulkan-llm-reduce` (validation on, 0 issues): sums match, sg=32 pinned. Only 7–24 GB/s because `HostBuffer` lives in system RAM, so the GPU reads over PCIe (wg 1024 ≈ 24 GB/s ≈ the PCIe link).
- **New `vulkan-llm-pcie`** (`cargo run --release -p vulkan-llm-runtime --bin vulkan-llm-pcie -- [--mib N] [--runs K]`), 256 MiB, validation-clean, round-trip verified:

  | Queue | H2D | D2H |
  |-------|-----|-----|
  | dedicated transfer (family 1) | 23.5 GB/s | 25.8 GB/s |
  | compute/graphics (family 0) | 8.1 GB/s | 6.1 GB/s |

  **The copy engine is ~3× faster than copies on the compute queue**, so M12 prefetch must use the transfer queue. At 1 GiB, D2H drops to ~15 GB/s (not investigated).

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

### 2. M0 leftovers + M1a ✓

- [x] `git init` + first commit (PLAN's weekly rhythm assumes git).
- [x] Install LunarG Vulkan SDK 1.4.363.0 (`C:\VulkanSDK\1.4.363.0`, via `winget install KhronosGroup.VulkanSDK`).
- [x] Enable `VK_LAYER_KHRONOS_validation` + debug-utils messenger behind `VULKAN_LLM_VALIDATION=1` ([crates/runtime/src/debug.rs](../crates/runtime/src/debug.rs)). Smoke counts validation warnings/errors (including teardown leak reports) and exits non-zero if any. Falls back with a warning when the layer isn't installed.
- [x] `$env:VULKAN_LLM_VALIDATION=1; cargo run -p vulkan-llm-runtime --bin vulkan-llm-smoke` prints `validation: on, 0 issue(s)` on the RTX 4090 (2026-11-21). **M0/M1a closed; next is M2.**

### 3. M2 — Device dossier ✓ (680M; 4090 pending)

Run: `cargo run -p vulkan-llm-runtime --bin vulkan-llm-dossier` → `profiles/device/<name>-<deviceid>.json` plus a pass/fail check list. Done on the 680M ([profiles/device/amd-radeon-tm-graphics-1681.json](../profiles/device/amd-radeon-tm-graphics-1681.json)); **run it on the 4090 and commit that JSON too.**

680M findings worth remembering: subgroup 32..=64 (default 64), required size supported on COMPUTE; **maxMemoryAllocationSize = maxBufferSize = 2 GiB** (weight loader must split big tensors); **32 KiB shared memory**; dedicated transfer family exists; driver advertises 16×16×16 coopmat (fp16/int8 + bf16/fp8 types `ash` 0.38 doesn't name) on RDNA2, which has no WMMA hardware, so treat as likely emulated until benchmarked.

- [x] Add `vulkan-llm-dossier` bin: `PhysicalDeviceSummary` plus queue families (flag the **dedicated transfer** family), memory heaps/types (device-local + host-visible / ReBAR), `timestampPeriod`, subgroup props incl. `minSubgroupSize` / `maxSubgroupSize` / `requiredSubgroupSizeStages` and supported ops, and support for `shaderFloat16`, 16/8-bit storage, `shaderInt8`, `VK_KHR_cooperative_matrix`, `VK_KHR_shader_integer_dot_product`, `VK_EXT_memory_budget`.
- [x] Write JSON to `profiles/device/<device>.json` (committed; dossiers are product data).
- [x] Cross-check against [workstreams/subgroup-wave32.md](workstreams/subgroup-wave32.md) checklist.

**Files to touch:** `crates/runtime/src/device.rs`, new `src/bin/dossier.rs`. Add `serde` + `serde_json` to the workspace.

### 4. M2b — Wedge feasibility (~2 days) ← **next, on the 4090 box**

Not measurable on the 680M: an iGPU has no PCIe link or separate VRAM.

- [x] Pinned H2D/D2H bandwidth probe (256 MB copies on the transfer queue): `vulkan-llm-pcie`, numbers in [Resume here](#-resume-here-paused-2026-11-27); RESULTS row still to add.
- [ ] llama.cpp Vulkan on the 4090 with a model larger than the cap: best `-ngl` (and `-ot` for an MoE) at batch 1, batch 8–32, and prefill → RESULTS.
- [ ] Napkin model (see [memory-orchestration.md](workstreams/memory-orchestration.md#napkin-math-do-this-before-building-m11-per-m2b)) → **pick the M13 scenario** and record it in PLAN.

### 5. M3 — Subgroup-32 reduction + timers ✓ (680M; 4090 pending)

Run: `cargo run -p vulkan-llm-runtime --bin vulkan-llm-reduce -- [--n N] [--wg 64..1024] [--runs K]`; test: `cargo test -p vulkan-llm-runtime` (GPU test skips if no device).

- [x] Kernel shaders in GLSL: `build.rs` compiles every `shaders/*.comp` with `glslc` from `VULKAN_SDK` (or PATH), embeds SPIR-V + sha256 (`spv::shader(name).spv_hash`). `vector_add.wgsl` still goes through naga for the smoke.
- [x] Device creation requires `apiVersion >= 1.3` and enables `subgroupSizeControl`, `computeFullSubgroups`, `synchronization2`, **`maintenance4`** (glslc's vulkan1.3 target emits `LocalSizeId` for `local_size_x_id`; validation caught it).
- [x] `subgroup_reduce.comp` (`subgroupAdd`, workgroup size = spec constant 0); pipeline pins `requiredSubgroupSize = 32` + `REQUIRE_FULL_SUBGROUPS`. Shader reports `gl_SubgroupSize`; host asserts 32. On the 680M it reports **32** (driver default is 64).
- [x] GPU timestamps (`vkCmdWriteTimestamp2` around the dispatch, masked by `timestampValidBits`, scaled by `timestampPeriod`).
- [x] Exact CPU reference (integer-valued inputs, so no tolerance) in `tests/subgroup_reduce.rs`.
- [x] New `compute.rs`: RAII `HostBuffer`, `ComputeKernel` (spec constants + required subgroup size), `Submitter` (timed dispatch). Use these for M4 instead of hand-rolled Vulkan.

### 6. M4 + M4a — GEMM/GEMV + autotune (**critical path**)

M4 doesn't depend on M2b's answer (M2b picks the M13 scenario for Phase 3), so start it on the 680M and do M2b at the 4090 when convenient. Build on `compute.rs` (`HostBuffer`, `ComputeKernel`, `Submitter`); tiles go in spec constants; respect the 680M's 32 KiB shared memory and 2 GiB buffer cap. Bandwidth reference on the 680M: ~72 GB/s (RESULTS, M3 row).

- [ ] `kernels` crate: FP16/FP32 tiled GEMM **and** a matrix-vector (M=1) kernel; tiles via specialization constants.
- [ ] `tune` crate gets a `[[bin]]`: `cargo run -p vulkan-llm-tune -- --kernel gemm --grid small` → `profiles/autotune/<device>.json`.
- [ ] Loader in `runtime` picks profile by device fingerprint ([strategy/autotuning.md](strategy/autotuning.md)).

Do **not** start GGUF or paging until **M4b** (loader reads autotune DB) works.

### 7. Parallel (low priority until M4)

- [ ] Fill [ggml-vulkan-notes.md](ggml-vulkan-notes.md) while profiling stock llama.cpp Vulkan on 4090 (M2b runs count).
- [ ] One row in [profiling/RESULTS.md](../profiling/RESULTS.md) for M1 wall time (optional).

## Milestone map (reminder)

```text
DONE         → M1 smoke, M1a validation, M2 dossier, M3 subgroup reduce + timers (680M)
YOU ARE HERE → M2b wedge feasibility on the 4090 (PCIe probe done; llama.cpp baseline next)
Next gate    → M4 GEMM/GEMV → M4a tune CLI
Critical     → M4b profile loader → M6–M9 decode → M10–M12 residency → M13 VRAM wedge
```

Full checklist: [PLAN.md](PLAN.md#milestone-checklist)

## Known gaps / tech debt

- **Allocation:** raw `vkAllocateMemory` in smoke; introduce `gpu-allocator` at M4+ (final allocator decision at M10).
- **Timestamps:** M1 only has wall clock; timestamp queries land in **M3** (autotune at M4a depends on them).
- **Device setup:** one queue on the first compute family plus one on the first dedicated transfer family (`DeviceContext::transfer`, M2b). Requires Vulkan 1.3 features + `hostQueryReset`. M12 still needs timeline semaphores and queue-ownership transfers (the M2b probe uses CONCURRENT buffers).
- **Smoke resource cleanup:** `harness.rs` (M1 smoke) still hand-rolls Vulkan objects and leaks them on early-return errors. New code uses the RAII types in `compute.rs`; port the smoke when touched.
- **Host-visible buffers only:** `HostBuffer` is host-visible/coherent. Fine on the iGPU; discrete-GPU kernels need device-local + staging (M4+).
- **Dossier needs Vulkan 1.3:** it goes through `DeviceContext::bootstrap`, which now refuses pre-1.3 devices. Split instance/device setup if you ever need to dossier an old GPU.
- **No CI yet:** add `scripts/check_perf.ps1` when the GEMM golden exists.
- **WGSL vs GLSL:** M1 uses `vector_add.wgsl` (naga). From M3 on, kernels are **GLSL via glslc**: naga can't emit specialization constants, cooperative matrix, or integer dot product.

## Machines

| Box | GPU | Use for |
|-----|-----|---------|
| Desktop | RTX 4090 (discrete, 24 GB) | M2b, perf numbers, M10–M13 wedge |
| Mini PC (`Ryzen 9 6900HX`) | Radeon 680M iGPU (RDNA2, UMA, wave32/64) | Correctness, subgroup-32 on AMD, kernel dev through M9. **Not** PCIe/VRAM-cap work |

Toolchain on the mini PC (installed 2026-11-27): rustup stable (1.100), VS 2022 Build Tools (C++), Vulkan SDK 1.4.363.0. Git Bash sessions may need `export PATH="/c/Users/Zepse/.cargo/bin:$PATH"` and `VULKAN_SDK` set until a new login picks them up.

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

**At the mini PC (680M):**

1. Start M4: FP16/FP32 tiled GEMM + M=1 GEMV in `crates/kernels`, checked against the CPU, tiles via spec constants.

**At the 4090 desktop:**

1. ~~Dossier, validated reduce + tests, PCIe probe~~ ✓ (2026-11-27).
2. After the Dr Light tests: follow [Resume here](#-resume-here-paused-2026-11-27) (llama.cpp Qwen3-Coder-30B baseline → RESULTS → Qwen 30B plan change → lock M13).

Note: `git fetch` over SSH failed from this box on 2026-11-27 (access rights), so push from somewhere that has the key.
