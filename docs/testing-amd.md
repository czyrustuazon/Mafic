# Testing on AMD (and dual-GPU)

Back: [HANDOFF.md](HANDOFF.md) · [PLAN.md](PLAN.md)

## Short answer

**Yes.** The same binary and **same SPIR-V** you run on the 4090 is what you run on Radeon. You are not maintaining a second CUDA-style backend for AMD.

| When | What to run |
|------|-------------|
| **Now** (any AMD with Vulkan: iGPU, RX, etc.) | `vulkan-llm-smoke` with AMD selected (below) |
| **4090 primary dev** | Default device picker prefers NVIDIA discrete |
| **W7800 / W7900 install day (M16)** | Smoke → dossier → full `tune` pass → compare RESULTS |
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

# Exact Vulkan physical device index (from enumerate order)
$env:VULKAN_LLM_DEVICE_INDEX = "1"
cargo run -p vulkan-llm-runtime --bin vulkan-llm-smoke
```

**AMD-only machine:** leave env unset; discrete AMD wins automatically.

---

## AMD bring-up checklist (M16, or early smoke)

1. **Driver:** Recent AMD **Adrenalin / Pro** driver with Vulkan 1.3+.
2. **Smoke:** `samples_ok: true`; `subgroup_size` logged (the default may read **64** on AMD, which is expected).
3. **Dossier (M2):** write `profiles/device/w7900.json` (or SKU name from `device_name`); confirm 32 ∈ [`minSubgroupSize`, `maxSubgroupSize`] and COMPUTE ∈ `requiredSubgroupSizeStages`.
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

- [ ] AMD: same SPIR-V + autotune → competitive decode on Radeon Pro.
- [ ] M13 wedge scenario re-run on AMD (VRAM cap + paging when M10+ exists).