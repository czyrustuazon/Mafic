# Testing on AMD (and dual-GPU)

Back: [HANDOFF.md](HANDOFF.md) · [PLAN.md](PLAN.md)

## Short answer

**Yes.** The same binary and **same SPIR-V** you run on the 4090 is what you run on Radeon. You are not maintaining a second CUDA-style backend for AMD.

| When | What to run |
|------|-------------|
| **Now** (any AMD with Vulkan: iGPU, RX, etc.) | `vulkan-llm-smoke` with AMD selected (below) |
| **4090 primary dev** | Default device picker prefers NVIDIA discrete |
| **M16 card install day** (mid-range AMD RDNA, Intel Arc) | `--bringup`: smoke → dossier → full `tune` pass → parity → compare RESULTS |
| **W7900 (later, for R4)** | Same `--bringup`, then the ROCm comparison |
| **Ongoing** | Every release: smoke on **both** vendors if both are in the machine |

Subgroup **32** on NVIDIA is intentional alignment with RDNA3 **Wave32**. **Caveat:** AMD drivers typically report a *default* `subgroupSize` of **64** (which is what the smoke prints) while supporting 32–64 through subgroup size control. From M3 on, kernels request `requiredSubgroupSize = 32`, so check the dossier's `minSubgroupSize` / `maxSubgroupSize` / `requiredSubgroupSizeStages`, not the smoke's number.

---

## Device selection (4090 + Radeon in one box)

Default scoring picks NVIDIA discrete. To test AMD without unplugging the 4090:

```powershell
# Prefer AMD (e.g. Radeon Pro)
$env:VULKAN_LLM_PREFER_VENDOR = "amd"
cargo run -p vulkan-llm-runtime --bin vulkan-llm-smoke

# Prefer NVIDIA (default behaviour, explicit)
$env:VULKAN_LLM_PREFER_VENDOR = "nvidia"
cargo run -p vulkan-llm-runtime --bin vulkan-llm-smoke

# Prefer Intel (e.g. Arc B580; a discrete Arc wins over an Intel iGPU)
$env:VULKAN_LLM_PREFER_VENDOR = "intel"
cargo run -p vulkan-llm-runtime --bin vulkan-llm-smoke

# Exact Vulkan physical device index (from enumerate order)
$env:VULKAN_LLM_DEVICE_INDEX = "1"
cargo run -p vulkan-llm-runtime --bin vulkan-llm-smoke
```

**AMD-only machine:** leave env unset; discrete AMD wins automatically.

---

## Day 1: one command (M16)

```sh
repro/run.sh  --bringup --models <dir with the GGUFs>     # Linux
repro\run.ps1 --bringup --models <dir with the GGUFs>     # Windows
```

This runs `cargo build` and `cargo test` (the op tests compare every kernel with the CPU
on the selected GPU), then `vulkan-llm-repro --bringup`. Steps run in order, and a failure
doesn't stop the rest. Each step logs to `repro/out/bringup-<slug>-<date>/NN-<step>.log`:

1. `smoke` and `subgroup-reduce` under the validation layers; `dossier` writes
   `profiles/device/<slug>.json`.
2. `tune`: `vulkan-llm-tune --kernel all --grid small`, then `--kernel gemv_q --grid full`.
   This writes `profiles/autotune/<slug>.json`. `--skip-tune` skips it.
3. `validation`: a short batched verify of the smallest model that fits, under the validation
   layers. It covers every pipeline the model uses.
4. `parity-*`: each model that fits, checked against the committed llama.cpp outputs
   (`parity/out/`), on the tensor-core path and the exact path (`--no-coopmat`).
5. The repro suites that fit the device's VRAM. A device without a band in
   `repro/manifest.json` records one.

At the end it lists the files to commit. With both GPUs installed, select AMD first:
`VULKAN_LLM_PREFER_VENDOR=amd`.

**Already handled for small devices.** Every pipeline's shared memory is computed from
its SPIR-V with its actual spec constants, and pipeline creation fails with a clear message
over the device limit. A pipeline whose shader uses subgroup operations must pin
`requiredSubgroupSize`. Kernels that would not fit pick a smaller configuration: the
multi-column GEMV stages x in 1024-value chunks, and prefill attention uses 16-position KV
tiles. On the 680M (32 KiB) both apply; RDNA3 (64 KiB) uses the 4090 configs. Buffers
larger than `maxMemoryAllocationSize`/`maxBufferSize` fail at allocation with the size.

**Emulating a smaller device on the 4090:** `VULKAN_LLM_MAX_SHARED=32K` and
`VULKAN_LLM_MAX_ALLOC=2G` lower the limits the runtime sees. With both set, `cargo test`
and 8B parity (tensor-core and exact paths) pass, as of 2026-12-04.

## AMD bring-up checklist (by hand)

1. **Driver:** Recent AMD **Adrenalin / Pro** driver with Vulkan 1.3+.
2. **Smoke:** `samples_ok: true`; `subgroup_size` logged (the default may read **64** on AMD, which is expected).
3. **Dossier (M2):** write `profiles/device/<slug>.json` (named from `device_name`); confirm 32 ∈ [`minSubgroupSize`, `maxSubgroupSize`] and COMPUTE ∈ `requiredSubgroupSizeStages`.
4. **Autotune (M4a+):** overnight `tune` for each kernel — **do not copy 4090 DB rows** ([autotuning.md](strategy/autotuning.md)).
5. **Profile:** Radeon GPU Profiler (RGP) for LDS/occupancy; RenderDoc works on both vendors.
6. **RESULTS.md:** duplicate benchmark rows with `GPU=amd` vs `nvidia`.

---

## What differs on AMD (tuning, not shaders)

| Layer | 4090 | AMD RDNA3 |
|-------|------|-----------|
| SPIR-V | Fixed | **Same binaries** |
| Tiles / LDS / workgroup | autotune DB | **New DB rows** |
| Profiling | Nsight | **RGP** + RenderDoc |
| L2 vs Infinity Cache | Large L2 forgives tuning | Often needs **LDS-aware** tiles ([memory-tiling.md](workstreams/memory-tiling.md)) |

No shader fork unless profiling proves **Wave64** wins a specific kernel (second pass only).

---

## Placeholders in config

[tuning_profiles.yaml](../configs/tuning_profiles.yaml) has `w7800` / `w7900` entries — fill after first AMD autotune, not before smoke passes.

---

## Success criteria (.task.md)

- [ ] M16: same SPIR-V + autotune → competitive decode on a mid-range AMD RDNA card and an Intel Arc. Intel uses the same `--bringup` steps; select it with `VULKAN_LLM_PREFER_VENDOR=intel`.
- [ ] Later (R4): the same on a Radeon Pro W7900.
- [ ] M13 wedge scenario re-run on AMD (VRAM cap + paging when M10+ exists).