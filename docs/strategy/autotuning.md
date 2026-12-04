# Autotuning strategy (from day one)

Back: [PLAN.md](../PLAN.md) · [VISION.md](../../VISION.md)

## Principle

**Manual YAML is bootstrap only.** Any kernel that matters for tokens/s must be:

1. **Searchable** — finite parameter grid per kernel.
2. **Measurable** — reproducible timer (timestamps or `VK_KHR_performance_query`).
3. **Persistent** — profile DB keyed by device + kernel + shape bucket.
4. **Selectable at runtime** — loader picks config before pipeline bind.

CUDA stacks hide this in libraries; a solo Vulkan runtime must **own** it early or every new GPU is a month of hand tuning.

## Timeline (locked to milestones)

| When | What |
|------|------|
| **M4** (first GEMM) | Hardcoded constants OK for 48 hours only |
| **M4a** (same sprint as M4) | `tune` CLI sweeps GEMM grid, writes DB |
| **M4b** | Runtime loads DB; fallback to YAML default if missing |
| **M6a** | Each new op registers its grid in one schema |
| **M13** | Wedge benchmark uses **autotuned** profiles, not hand-picked |
| **M16 (consumer AMD / Intel day 1)** | overnight `tune` on each new card; ship DB fragment in repo or download |

## Profile DB (v1 schema)

v1: one **JSON** file per device, `profiles/autotune/<device>.json` (diffable, committable, no native SQLite dependency). Move to SQLite only if row counts make JSON painful.

```text
device_fingerprint   # vendorID:deviceID:driver_version hash
kernel_id            # e.g. gemv_q4k_f32acc
variant              # SPIR-V variant: scalar | coopmat | intdot
subgroup_size        # required size used (32)
dtype_layout           # quant + accumulation type
shape_bucket         # e.g. M<=1024, N<=4096, K<=4096
params_blob          # serialized tile/workgroup/unroll
median_ns            # from last tune
spv_hash             # sha256 of the embedded SPIR-V variant (computed in build.rs)
created_at
```

**Invalidation:** Bump `spv_hash` or driver fingerprint → mark stale; re-tune on next run or explicit `tune` command.

### As implemented (M4a, 2026-11-28)

`crates/tune/src/db.rs`, file `profiles/autotune/<slug>.json` (slug = same stem as `profiles/device/`):

```text
schema_version: 1
device { name, slug, fingerprint }            # fingerprint = vendor:device:driver_version (hex)
entries[] {
  kernel_id          gemv | gemm
  variant            scalar                   # later coopmat | intdot
  dtype              f16w_f32acc | f32w_f32acc
  subgroup_size      32 (gemv) | null (gemm doesn't pin)
  shape {m,n,k}, shape_bucket "m1_n4096_k2048"  # v1: exact shapes; loader picks nearest
  tensor             model tensor name (informational)
  params             { name: u32 }            # spec constants: gemv wg_size/rows, gemm bm/bn/bk/tm/tn
  median_ns
  default_params, default_median_ns, speedup_vs_default   # untuned baseline, same sweep
  configs_tried, configs_failed, grid, warmup, runs
  spv_hash, fingerprint, created_unix
}
```

Key = (kernel_id, variant, dtype, shape); re-tuning a key replaces that row and keeps the rest. Every config is checked against the CPU (outputs NaN-poisoned first) before it may win; the default is always swept first and must pass, since it is the runtime fallback. Grids: `crates/tune/src/grid.rs` (`small` / `full`, ≤ 200 configs).

Run: `cargo run --release -p vulkan-llm-tune -- [--kernel gemv|gemm|all] [--grid small|full] [--wtype f16|f32|all] [--shapes <substr>] [--dry-run]`.

## Search space (solo-bounded)

Start small; expand only when RESULTS says math-bound:

| Kernel | Parameters (example) |
|--------|----------------------|
| GEMM | `TILE_M`, `TILE_N`, `TILE_K`, `wg_x`, `wg_y`, `K_UNROLL` |
| GEMV (decode) | rows per workgroup, `wg_x`, K-split, vector width |
| Softmax | rows per workgroup, subgroup tile |
| Attention block | `BLOCK_Q`, `BLOCK_KV`, LDS budget |

Cap combinations (e.g. max 200 configs per kernel per device). Random sample if grid exceeds cap.

## Measurement protocol

1. Allocate buffers once per session.
2. Warm-up: 10 dispatches (discard).
3. Time with GPU timestamp queries (`vkCmdWriteTimestamp2` × `timestampPeriod`), not wall clock.
4. Record: 100 dispatches, take **median**.
5. Keep each dispatch well under the Windows ~2 s TDR limit; skip configs that time out.
6. Pin GPU clocks only if you document it in RESULTS (optional, for compare).

## CI / regression (local script is enough at first)

```text
scripts/check_perf.ps1:
  cargo run -p vulkan-llm-tune -- --verify-only --kernel gemm --device 4090
  fail if median_ns > golden * 1.05
```

Run before tag releases.

## Relationship to tuning_profiles.yaml

[configs/tuning_profiles.yaml](../../configs/tuning_profiles.yaml) provides:

- **VRAM budgets** for paging (not autotune).
- **Default/fallback** kernel params when DB has no row.
- Human-readable seeds for first `tune` sweep centers.

Autotune **overwrites** DB entries; YAML does not drift as source of truth for perf.

## What autotuning is not (v1)

- Not AutoTVM / Halide magic.
- Not tuning across full 70B end-to-end (tune **kernels**, not whole graphs).
- Not required for host-side paging logic (M10–M12)—but M13 wedge must use tuned GPU path.