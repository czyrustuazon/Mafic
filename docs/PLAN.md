# Solo execution plan

Back: [VISION.md](../VISION.md) · [.task.md](../.task.md)

Assumptions: **one developer**, **Rust + Vulkan**, **standalone runtime**, **autotuning is infrastructure** (not a late add-on), **4090 now → affordable non-NVIDIA consumer cards (AMD RDNA, Intel Arc) at M16 → Radeon Pro later, for R4**.

Time units are **calendar months** at sustained solo pace; adjust if part-time.

```mermaid
flowchart TB
  subgraph phase0 ["Phase 0 — Months 0–1"]
    A[Runtime skeleton]
    B[Device dossier + subgroup-32 + timestamps]
    W[Wedge feasibility numbers]
  end
  subgraph phase1 ["Phase 1 — Months 1–4"]
    C[GEMM/GEMV + autotune loop]
    D[Profile DB v1]
  end
  subgraph phase2 ["Phase 2 — Months 3–8"]
    E[Kernel MVP set]
    F[GGUF load + tokenizer + 8B decode]
  end
  subgraph phase3 ["Phase 3 — Months 6–10"]
    G[Residency + paging + overlap]
    H[Wedge benchmarks]
  end
  subgraph phase4 ["Phase 4 — Months 9–12"]
    I[serve API]
    J[Public reproducible benches]
  end
  subgraph phase5 ["Phase 5 — When AMD arrives"]
    K[AMD CI + retune]
  end
  subgraph phase6 ["Phase 6 — Year 2+: GenAI beyond text"]
    L[GenAI baselines + op set v2 + loaders v2]
    N[VLM → image → STT → TTS → video]
  end
  A --> B --> C --> D
  B --> W --> G
  C --> E --> F
  D --> E
  F --> G --> H
  H --> I --> J
  D --> K
  J --> L --> N
```

Phase 2 and 3 **overlap** once F has a minimal decode loop (paging tests need real layer boundaries).

---

## Plan review — 2026-11-20

Reviewed against the repo at M1. The overall shape (harness → autotune → decode → wedge) holds. Changes made:

| # | Problem found | Change |
|---|---------------|--------|
| 1 | **Shader toolchain can't reach the plan.** M1 compiles WGSL with naga. naga resolves WGSL `override`s *before* emitting SPIR-V (no `OpSpecConstant`), and has no cooperative-matrix or integer-dot-product support. That breaks the "change tiles without recompiling SPIR-V" exit gate and caps prefill perf. | **Decision at M3: GLSL → SPIR-V via `glslc`** (same as ggml-vulkan). Specialization constants (`layout(constant_id=…)`) drive tiles and shared-memory array sizes. Keep naga/WGSL only for the M1 smoke. See [Shader toolchain](#shader-toolchain-decided-at-m3). |
| 2 | **Subgroup-32 on AMD isn't automatic.** AMD drivers usually report `subgroupSize = 64` and choose wave32 or wave64 per pipeline. The smoke only prints the device default, and the logical device enables no features. | M2 logs `minSubgroupSize`/`maxSubgroupSize`/`requiredSubgroupSizeStages`. M3 enables Vulkan 1.3 `subgroupSizeControl` + `computeFullSubgroups` and creates subgroup kernels with **`requiredSubgroupSize = 32`**. |
| 3 | **Autotune needs GPU timers before M4a**, but timestamps were deferred to M5. | `vkCmdWriteTimestamp2` + `timestampPeriod` moved into **M3** (harness feature). |
| 4 | **The M13 wedge baseline was wrong, and the headline is at risk.** The real competitor under a VRAM cap is llama.cpp with **partial offload** (`-ngl N`, `-ot` for MoE experts), not "no paging". At batch 1, PCIe 4.0 (~25 GB/s practical) is slower than desktop DDR5 running CPU layers (~60–80 GB/s). For example, 70B Q4_K_M (~42 GB) under a 16 GB cap streams ~28 GB per token, which caps out under 1 tok/s, so a CPU-offload baseline likely wins. Streaming only pays off when each weight transfer is shared by many tokens (prefill, batched or multi-tenant decode). | New **M2b wedge feasibility** step in Phase 0: measure pinned H2D bandwidth and llama.cpp partial-offload numbers, then **lock the M13 scenario** with napkin math before Phase 3. M13 now names the baseline. |
| 5 | **The decode path was under-specified.** Batch-1 decode is dominated by **quantized GEMV** (memory-bound), not tiled GEMM. Q4_K_M files also contain **Q6_K** tensors. There was no tokenizer, attention/KV cache, SwiGLU, or embedding lookup. | M4 covers GEMM *and* GEMV. M6 lists the full Llama op set. M8 requires Q4_K **and** Q6_K plus a GGUF-vocab BPE tokenizer. M9 compares **logits** as well as tokens. |
| 6 | **The critical path skipped M7 and M12.** You can't decode without the graph executor (M7), and copy/compute overlap (M12) is what makes paging competitive. | Critical path updated below (and in `.task.md`). |
| 7 | **Windows WDDM can silently demote VRAM to system memory**, which breaks "no silent OOM" and skews benchmarks. | M10 uses `VK_EXT_memory_budget`; wedge benches log heap budget/usage (and are re-run on Linux before publishing). |
| 9 | **(2026-11-27) Test model changed to Qwen 30B.** Requested change: tests use Qwen3-30B-A3B instead of Llama-3 8B. It's an MoE (`qwen3moe`, 48 layers, 128 experts, 8 active, ~3.3B active params). Q4_K_M is ~17–18.6 GB, which fits the 4090 whole but **not a 16 GB cap**, so it doubles as the natural M13 wedge model (expert streaming). | See [Test models](#test-models). M6 adds QK-norm and MoE ops. M8 targets `qwen3` + `qwen3moe` with the Qwen2 BPE pre-tokenizer. M9 and M13 run on Qwen3-30B-A3B. Bring-up and the 680M use dense Qwen3-8B. |
| 10 | **(2026-11-28) M9 "greedy tokens match for ≥64 tokens" is unachievable against llama.cpp by any exact implementation.** llama.cpp quantizes activations (Q8_1 on CUDA, Q8_K on CPU); its own CUDA and CPU backends disagree by 0.4–0.8 nat (mean, mid-probability tokens) and flip top-1 at near-ties. Our GPU matches an f64 CPU reference to 1e-4 logits, and that reference diverges from llama.cpp at the same near-ties. No `llama-eval-callback` in the local build for per-layer dumps. | M9 gates on teacher-forced logprobs relative to llama.cpp's CUDA-vs-CPU floor, plus exact GPU-vs-CPU-reference checks (hidden states, expert ids, logits). Free-running identity is reported. |
| 8 | **Repo hygiene contradictions:** `.gitignore` ignored device dossiers and `shaders/spv/` that the plan says to commit/archive. The tune command differed between docs. `rust-version = 1.75` but the code uses C-string literals (1.77+). The project is not a git repo yet. | Fixed `.gitignore` and `rust-version`. SPIR-V stays a build artifact, linked to the DB via `spv_hash`. One tune command: `cargo run -p mafic-tune --`. Run `git init` before M2. |

---

## Test models

Correctness and benchmark tests target **Qwen 30B**: one architecture family (Qwen3), with a dense model for bring-up and the MoE for acceptance.

| Role | Model | GGUF arch | Size (Q4_K_M) | Where used |
|------|-------|-----------|---------------|------------|
| **Acceptance / wedge** | **Qwen3-30B-A3B** (local file: `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf`) | `qwen3moe` | 17.3 GB | M9 parity vs llama.cpp, M2b baseline, M13 wedge (4090, full and 16 GB cap) |
| Bring-up | Qwen3-8B | `qwen3` (dense) | 4.7 GB | First M8/M9 green on both boxes; the 680M's end-to-end model (the 30B doesn't fit its ~12 GB host-visible heap) |

Shapes to tune for and test (Qwen3-30B-A3B, from the model config; confirm from GGUF metadata at M8): hidden 2048; 32 query heads and 4 KV heads, head_dim 128 (q 4096, kv 512); per-expert FFN 768; 128 experts, top-8; vocab 151 936; RoPE θ = 1e6 (confirmed from GGUF 2026-11-28: **Qwen3-Coder-30B-A3B uses θ = 1e7**, Qwen3-8B 1e6; the loader reads it from metadata); RMS-norm eps 1e-6. M4/M4a GEMV shape buckets should include these (2048→4096, 2048→512, 4096→2048, 2048→768 per expert, 768→2048, 2048→151 936).

Both models share the attention block (GQA + per-head **QK RMS-norm**), the tokenizer (byte-level BPE, Qwen2 pre-tokenizer regex) and the chat template, so the dense model de-risks everything except routing.

---

## Phase 0 — Foundation (month 0–1)

**Theme:** Prove the runtime shell and Wave32 assumptions; get wedge numbers early.

| ID | Milestone | Done when |
|----|-----------|-----------|
| M0 | Toolchain | Rust ≥ 1.77 builds; **git repo initialized**; Vulkan SDK installed (for `glslc` + validation layers); 4090 validated |
| M1 | Compute harness | `vkCmdDispatch` smoke test; fence ✓ (done) |
| M1a | Debug hygiene | `VK_LAYER_KHRONOS_validation` + debug-utils messenger enabled in debug builds (env toggle); smoke is validation-clean |
| M2 | Device dossier | Dump limits, queue families (incl. **dedicated transfer** family), memory heaps/types (incl. device-local+host-visible / ReBAR), `timestampPeriod`, subgroup props (`subgroupSize`, `min/maxSubgroupSize`, `requiredSubgroupSizeStages`, supported ops), feature support for `shaderFloat16`, `storageBuffer16BitAccess`, `shaderInt8`/8-bit storage, `VK_KHR_cooperative_matrix`, `VK_KHR_shader_integer_dot_product`, `VK_EXT_memory_budget` → `profiles/device/<name>.json` |
| M2b | **Wedge feasibility** | Measure pinned H2D/D2H bandwidth (one 256 MB copy loop on transfer queue) ✓ `mafic-pcie`. Run llama.cpp (Vulkan) on 4090 with **Qwen3-30B-A3B Q4_K_M** at full VRAM and under a 16 GB cap (`-ngl 99` + `--n-cpu-moe` / `-ot exps=CPU`) at batch 1, batch 8–32, and prefill. Write the napkin model in RESULTS and **pick the M13 scenario** |
| M3 | Subgroup-32 kernel + timers | GLSL toolchain in place; `subgroupAdd` reduction matches CPU; pipeline created with `requiredSubgroupSize = 32` (subgroup-size-control enabled); GPU timestamps around dispatch reported in ns |

**Exit gate:** M1–M3 green and M2b written up before any GEMM work.

Refs: [workstreams/subgroup-wave32.md](workstreams/subgroup-wave32.md), [profiling.md](profiling.md)

### Shader toolchain (decided at M3)

- **Source:** GLSL `#version 460` + `GL_KHR_shader_subgroup_*`, `GL_EXT_shader_explicit_arithmetic_types`, later `GL_KHR_cooperative_matrix`.
- **Compile:** `build.rs` invokes `glslc` from `VULKAN_SDK` (fail with a clear message if missing); output embedded with `include_bytes!` plus a sha256 used as `spv_hash`. (Fallback if build friction hurts: `shaderc` crate, at the cost of a CMake build.)
- **Tunables:** specialization constants (tile sizes, workgroup size via `local_size_x_id`, shared-array lengths). Changing them means **new pipeline, same SPIR-V**.
- **Variants:** when a capability changes the code (coopmat vs scalar, int-dot vs fp), compile separate SPIR-V **variants**; autotune picks a `(variant, params)` pair. "Same SPIR-V across vendors" means the same *set* of variants, not one blob.

---

## Phase 1 — GEMM + autotuning (months 1–4)

**Theme:** First hot kernels + **measure → search → persist → load** pipeline. YAML in [configs/tuning_profiles.yaml](../configs/tuning_profiles.yaml) is **seed data** only; the DB wins at runtime.

| ID | Milestone | Done when |
|----|-----------|-----------|
| M4 | Parametric GEMM + GEMV | FP16/FP32 tiled GEMM **and** a matrix-vector kernel (decode shape, M=1); correct vs CPU on the [Qwen3-30B-A3B shapes](#test-models); tiles/workgroup via spec constants |
| M4a | **Autotune harness v1** | `cargo run -p mafic-tune -- --kernel gemm --grid small` sweeps ≤200 configs, writes `profiles/autotune/<device>.json` |
| M4b | Profile loader | Runtime picks best cached `(variant, params)` for `(device_fingerprint, kernel, dtype, shape bucket)`; falls back to YAML seed |
| M5 | Roofline baseline | Top GEMM *and* GEMV config in [profiling/RESULTS.md](../profiling/RESULTS.md) as % of peak BW / FLOPs; bottleneck tagged |

**Autotune v1 scope (solo-minimal):**

- Grid search over bounded tile/workgroup set (not ML).
- Fixed repetition + warm-up; GPU timestamps; store median ns.
- Keep single dispatches short (<100 ms) — Windows TDR resets the device at ~2 s.
- CI (local script): regression >5% vs stored golden fails.

Detail: [strategy/autotuning.md](strategy/autotuning.md)

**Exit gate:** Changing tiles does not require recompiling SPIR-V; autotune reproduces best-known perf on 4090 after cold start; GEMV reaches ≥70% of measured DRAM bandwidth.

---

## Phase 2 — Inference kernel MVP (months 3–8)

**Theme:** Enough graph to run **Qwen3-30B-A3B (Q4_K_M)** correctly, brought up on dense Qwen3-8B first. See [Test models](#test-models).

| ID | Milestone | Done when |
|----|-----------|-----------|
| M6 | Op set v1 | Embedding lookup (get_rows), RMS norm (incl. per-head **QK-norm**), RoPE (NeoX, θ from GGUF), attention (naive, GQA-aware; KV cache write + read), softmax (subgroup-32), SwiGLU/SiLU-mul, residual add, **fused dequant GEMV** (Q4_K, Q6_K) for decode, dequant + GEMM for prefill. **MoE:** router GEMV + softmax + top-8 select (renormalized weights), **expert-gather GEMV** (per-token expert ids index the stacked `ffn_*_exps` tensors, like ggml `mul_mat_id`), weighted expert sum |
| M6a | Autotune per kernel | Each op registers sweep ranges in `tune` crate (expert GEMV tuned at the 2048↔768 expert shapes) |
| M7 | Graph executor | Static layer loop; pipelines/descriptors cached; **one command buffer per token**; KV cache allocation; data-dependent expert ids stay on the GPU (indirect indexing, no host round-trip per layer) |
| M8 | GGUF loader subset | Qwen3 family only (`qwen3` dense + `qwen3moe`); Q4_K_M quant mix (expected **Q4_K + Q6_K + F32**; confirm by dumping the GGUF tensor types and add whatever else appears); mmap + upload to device, splitting tensors over the 680M's 2 GiB allocation cap; **byte-level BPE tokenizer from GGUF vocab/merges** (Qwen2 pre-tokenizer regex) + greedy sampler |
| M9 | End-to-end decode | First on **Qwen3-8B** (both boxes), then **Qwen3-30B-A3B** on the 4090. 3 fixed prompts × 64 tokens (`parity/run.sh`), **teacher-forced on llama.cpp CUDA's greedy tokens**: (a) GPU vs our f64 CPU reference (`graph::reference`) — per-layer hidden, MoE expert sets and logits exact to f32 rounding; (b) vs llama.cpp top-10 logprobs within 1.25× (mean) / 1.5× (max) of llama.cpp's own CUDA-vs-CPU spread, every top-1 flip a near-tie (< 0.5 nat both sides). Free-running 64-token identity is reported, not gated (see change 10) |

**Solo rule:** One quant mix, one architecture family (Qwen3) until M9 passes. Add Q5/Q8, Llama and Mistral after wedge benches.

Refs: [workstreams/memory-tiling.md](workstreams/memory-tiling.md), [ggml-vulkan-notes.md](ggml-vulkan-notes.md)

**Exit gate:** M9 on Qwen3-30B-A3B + decode tokens/s within ~2× of llama.cpp Vulkan on 4090 for the same model (honest baseline), or a clear bottleneck documented in RESULTS. Prefill gap may stay larger until cooperative-matrix variants land (Phase 5.1). **Met 2026-11-28 (4090):** M9 passes on both models; decode 219 vs llama.cpp Vulkan 258 tok/s (0.85×) on the 30B, 142 vs 159 (0.89×) on the 8B; prefill 0.66× (30B) / 0.25× (8B).

---

## Phase 3 — Residency wedge (months 6–10)

**Theme:** **Kill-the-monopoly slice #1**: best inference under a VRAM cap, **in the scenario M2b showed is winnable**.

| ID | Milestone | Done when |
|----|-----------|-----------|
| M10 | Budget allocator | Enforce `vram_budget_bytes`; track `VK_EXT_memory_budget` heap usage; no silent OOM / no WDDM demotion during benches. `gpu-allocator` vs custom decided here |
| M11 | Block residency | Layer/weight shards 64–256 MB; **cost model** chooses resident vs streamed per tensor (lookahead order is known in a static graph, so prefer it over LRU) |
| M12 | Copy/compute overlap | Second logical queue on the **dedicated transfer family**; timeline semaphores; pinned staging ring; prefetch layer *N+1* during *N*; Nsight shows overlap |
| M13 | **Wedge benchmark** | **Scenario locked 2026-11-28 (M2b):** **Qwen3-30B-A3B Q4_K_M under a 16 GB cap**, measuring **prefill (pp512) and batched decode (B=16–32) throughput**. About 10 expert layers (~3.4 GiB) live off-GPU and are streamed or cached over the copy engine, against llama.cpp's best `--n-cpu-moe` (CUDA at the cap: pp512 ≈ 1670 t/s, decode B=16/32 = 353/171 t/s). Targets: **≥1.5× prefill and ≥1.3× the best batched-decode number**. Batch-1 decode is reported but isn't the headline (the CPU-expert path ties or wins there). Napkin model: [RESULTS § M2b](../profiling/RESULTS.md#m2b-napkin-model--qwen3-30b-a3b-q4_k_m-under-a-16-gb-cap-2026-11-28). Baseline: **llama.cpp Vulkan with best `-ngl`/`-ot` partial offload** on the same box; CUDA llama.cpp too if same config is possible. Report tokens/s **and** the PCIe/DRAM roofline for the scenario |

Refs: [workstreams/memory-orchestration.md](workstreams/memory-orchestration.md)

**Exit gate:** M13 shows **you win on tokens/s under cap** against the strongest llama.cpp config, not a strawman.

---

## Phase 4 — Adoption surface (months 9–12)

**Theme:** People can run it without reading your source.

| ID | Milestone | Done when |
|----|-----------|-----------|
| M14 | `serve` | OpenAI-compatible `/v1/chat/completions` (minimal, streaming SSE); chat template from GGUF metadata |
| M15 | Repro bundle | Script + model hash + profile DB + expected tokens/s band; runs on Linux and Windows |
| M16 | Consumer cards day 1 | The same SPIR-V runs on **one mid-range AMD RDNA card (16 GB class, e.g. RX 7600 XT / RX 9060 XT 16GB)**, **one Intel Arc (e.g. B580 12 GB)** and the 680M iGPU. On each: `--bringup` passes (smoke, dossier, tune, parity), and the device profile, autotune JSON and repro band are committed. RESULTS has Qwen3-8B and Qwen3-30B-A3B rows at the card's real VRAM |

**Exit gate:** External reader reproduces M13 or M15 numbers on 4090 from your repo instructions.

**Why consumer cards first (decided 2026-12-03).** The project exists so local AI isn't limited to flagship NVIDIA cards. The proof is the same binary running well on cards people already own, not on a $4,000 workstation card. The current device requirements (Vulkan 1.3, subgroup size control, pinned subgroup 32) already admit NVIDIA GTX 10-series and later, all AMD RDNA, and probably Intel Arc. Legacy wave64-only GPUs (GCN: RX 470/570/580, Vega) are out of scope. The **W7900** moves to R4: it is where the "48 GB pro card, faster than ROCm" headline and the "does paging still matter at 48 GB" question get answered.

---

## Phase 5 — Widen the pie (year 2+, still solo-paced)

Prioritize in order when prior phase exit gates hold:

1. **Prefill fast path**: `VK_KHR_cooperative_matrix` GEMM variants (4090 tensor cores, RDNA3 WMMA), then blocked FMHA / flash-style attention; autotune block sizes. **First pass landed 2026-11-28** (`gemm_qcm` f16→f32 coopmat, `attn_prefill` scalar query blocks): 30B prefill 3329 tok/s warm (llama.cpp CUDA 9613); remaining: staging-bound GEMM, tensor-core attention, block-size autotune.
2. **Speculative decoding** (added 2026-12-03, for budget cards). Batch-1 decode is limited by memory bandwidth: tok/s ≈ bandwidth ÷ bytes read per token, about 64 tok/s at most for Qwen3-8B Q4_K_M on a 320 GB/s RX 9060 XT. A small draft model proposes k tokens and the target model checks all k in one forward pass, so one read of the target's weights can yield several tokens. Typical gain is 1.5–2.5× at batch 1, depending on how often the draft is accepted.
   - **Draft model:** a small model from the same family, sharing the tokenizer (e.g. Qwen3-0.6B/1.7B for Qwen3-8B and 30B-A3B). It runs on the same device, with its own KV cache and residency budget.
   - **Verify pass:** reuse the prefill path for k+1 positions (`prefill_multi` already scores several positions in one pass). Roll back KV for rejected tokens. Greedy acceptance first, then rejection sampling, so the output distribution matches the target model exactly.
   - **Later:** a draft-free variant (n-gram / prompt-lookup, or self-speculation), which needs no second model. Pick k per device with the autotuner.
   - **Done when:** output matches plain decode (greedy: identical tokens; sampled: same distribution, checked statistically), and RESULTS shows the batch-1 speedup and acceptance rate on the 4090 and the M16 cards, including the 30B at a 16 GB cap. `serve` uses it for batch-1 requests.
3. **More quants**: Q5_K, Q8_0, IQ quants as demand dictates (low-bit IQ3/IQ2 also cut bytes per token on low-bandwidth cards); `VK_KHR_shader_integer_dot_product` variants; 8-bit KV cache.
4. **More MoE / GQA variants**: basic MoE (Qwen3-30B-A3B) is now in Phase 2. Later: shared experts, other routers (DeepSeek, Qwen3.x MoE), and smarter expert caching informed by M13.
5. **Multi-GPU**: copy-engine staging first; true collectives last.
6. **Other Vulkan** (Intel Arc is covered at M16): Intel iGPUs, Qualcomm/ARM; autotune DB row per vendor; same SPIR-V variants.
7. **Int8 tier for GPUs without matrix cores** (added 2026-12-09, after the 680M bring-up). Without tensor cores, prefill and batched decode run f32 FMAs on dequantized weights. That is compute-bound on GPUs with weak FP32 and accelerated int8 dot products. On the 680M (RDNA2), llama.cpp Vulkan, also without matrix cores, gets pp512 236 vs our ~70 and 2.2–4.4× our batched decode at B=8–32 (Qwen3-8B, b12032). This tier serves AMD RX 6000 (RDNA2, very common), NVIDIA GTX 10/16 and older Intel iGPUs. It is not needed for the M16 targets (RDNA4 and Arc have matrix hardware).
   - **Work:** reuse the int8 GEMV (`quant_q8` + `gemv_dot_*`, today MoE-only and coopmat-only) for dense batched decode and for the non-coopmat path; add an int8 dot-product GEMM for prefill (llama.cpp MMQ-style). Thresholds per device in the autotune profile.
   - **When:** after the discrete M16 runs. Decide by how much the RX 6000 class matters to the pitch. The 680M is the dev box (same RDNA2 ISA).
   - **Done when:** on the 680M, Qwen3-8B pp512 and B=8–32 decode are at or above llama.cpp Vulkan on the same chip; batched verify and parity hold.

---

## Phase 6 — GenAI beyond text (year 2+)

**Theme:** **Kill-the-monopoly slice #2**: the same runtime runs vision-language, image, speech and video models with no CUDA, and it **rivals the CUDA stacks** people use today.

**Gate:** Phase 6 starts after the **Phase 4 exit gate**. M17–M19 may overlap Phase 5.1, since tensor-core flash attention is shared work. Nothing here goes on the LLM critical path.

**What "rival" means.** Each modality milestone is done only when all four hold, measured against the baseline locked at M17:

| # | Criterion | Meaning |
|---|-----------|---------|
| R1 | **Quality parity** | Output matches the reference implementation within the gate given for that milestone (like M9, not "looks right") |
| R2 | **Near-parity on NVIDIA** | ≥ 0.8× the fastest CUDA stack on the 4090 at full VRAM |
| R3 | **Win under a VRAM cap** | ≥ 1.3× the best offload mode of the CUDA stack (ComfyUI `--lowvram` / block-swap, diffusers CPU offload, llama.cpp partial offload) at the cap named in M17 |
| R4 | **Win on AMD** | Beat PyTorch + ROCm on AMD: first on the M16 consumer card (where ROCm supports it), then on a W7900 (48 GB) when one is bought. This is the headline: "same binary, faster than ROCm" |

R3 and R4 are the attention-getters, and they're also where the wedge is real. Diffusion and video DiT steps at thousands of tokens are **compute-bound**, so streaming weights over PCIe hides behind compute much better than LLM batch-1 decode does. Residency (M11/M12) carries over directly.

### Shared foundation

| ID | Milestone | Done when |
|----|-----------|-----------|
| M17 | **GenAI baselines + feasibility** (the M2b of Phase 6) | For each target model below, measure the CUDA reference on the 4090 at full VRAM and under a 12 GB and a 16 GB cap: llama.cpp `mtmd` (VLM), faster-whisper + whisper.cpp CUDA (STT), diffusers + ComfyUI + stable-diffusion.cpp CUDA (image), the reference PyTorch TTS, ComfyUI Wan/LTX workflows (video). Add PyTorch + ROCm numbers on the M16 AMD card (and the W7900 once bought). Write a napkin model per modality in RESULTS, then **lock the target model, cap and R2/R3 numbers** for each |
| M18 | **Op set v2** | conv1d/2d/3d and transposed conv as implicit GEMM (scalar + coopmat variants); LayerNorm, GroupNorm, GELU, nearest/bilinear upsample; adaLN modulation; **non-causal tensor-core flash attention** for 4k–75k-token sequences (Phase 5.1 work generalized); cross-attention; BF16 and FP8 weights plus Q8_0/Q4_K for DiT GGUFs. Every op registers autotune ranges (M6a pattern) and passes vs a CPU reference |
| M19 | **Loaders v2** | safetensors (diffusers layout and ComfyUI single-file), GGUF for non-LLM archs (stable-diffusion.cpp / ComfyUI-GGUF conventions, llama.cpp `mmproj`), LoRA merge at load time; tokenizers: SentencePiece unigram (T5), CLIP BPE; image/audio I/O (PNG, WAV, resampling) in a small `media` module |

### Modalities (in this order)

The order is reuse first, then attention: the VLM is nearly free on top of the LLM path, image generation is the biggest attention win, and video comes last because it needs everything else.

| ID | Modality | Target (confirm at M17) | Done when |
|----|----------|-------------------------|-----------|
| M20 | **Vision-language** | Qwen-VL family (stays in the Qwen test family; dense first, then the MoE variant) | ViT encoder + projector from `mmproj`, dynamic resolution, M-RoPE. **R1:** teacher-forced logprob gate vs llama.cpp `mtmd`, same method as M9. Time-to-first-token reported for image encode + prefill. `serve` accepts `image_url` parts in `/v1/chat/completions` |
| M21 | **Image generation** | Flux-class DiT first (12B; with T5-XXL it doesn't fit 16 GB at FP16, so it's the wedge model), SDXL UNet second | Text encoders (CLIP-L, T5-XXL), DiT/UNet, tiled VAE decode, flow-matching / Euler samplers, LoRA. **R1:** with the same initial latent injected, per-step latents match diffusers within a cosine/PSNR gate and the final image is ≥ 30 dB PSNR vs the FP16 reference. **R3 headline:** Flux under a 12 GB cap vs ComfyUI's best offload. `/v1/images/generations` |
| M22 | **Speech-to-text** | Whisper large-v3 and turbo | Conv front-end + encoder, decoder with cross-attention and KV cache, beam search, batched decode. **R1:** WER on a fixed LibriSpeech test-clean subset within 0.1 absolute of the reference. **R2:** real-time factor vs faster-whisper FP16. `/v1/audio/transcriptions` |
| M23 | **Text-to-speech** | Pick at M17 by demand: an LLM-backbone TTS (reuses the decode path + a neural codec decoder) or a small non-autoregressive model | Codec/vocoder decoder (conv1d, transposed conv). **R1:** mel-spectrogram distance vs the reference under a fixed seed. **R2:** real-time factor and time to first audio chunk. Streaming `/v1/audio/speech` |
| M24 | **Video generation** | Wan-class DiT (small model for bring-up, 14B as the wedge) or LTX-Video | 3D causal VAE (conv3d, temporal tiling), DiT over tens of thousands of tokens (flash attention required; sequence tiling to fit activations). **R1:** same latent-injection gate as M21. **R3 headline:** 14B under a 16 GB cap vs ComfyUI block-swap |
| M25 | **GenAI repro + public bench** | All shipped modalities | M15-style bundle per modality (model hash, profile DB, expected band), 4090 + the M16 consumer cards (+ W7900 if bought), R2/R3/R4 tables published |

**Solo rule (Phase 6):** one model per modality until its R1 gate passes, and one modality at a time. A modality that misses R2 after a time-boxed tuning pass ships anyway if it wins R3 or R4, with the gap documented in RESULTS (same honesty rule as the Phase 2 exit gate).

**Exit gate:** at least **image generation and one other modality** meet R1 + R3, and M25 is reproduced by an external reader.

---

## Weekly rhythm (solo)

| Day | Focus |
|-----|--------|
| Mon | One milestone task; update PLAN checkbox in git |
| Wed | One autotune or profile regression run |
| Fri | One RESULTS row or ggml note |

---

## Critical path (do not reorder)

```text
M1 → M2 → M2b → M3 → M4 → M4a → M4b → M6 → M7 → M8 → M9 → M10 → M11 → M12 → M13
```

Parallel **read-only**: ggml-vulkan notes, Nsight on stock llama.cpp (feeds M6/M13 expectations). M2b's llama.cpp runs double as the first ggml profiling session.

---

## Crate layout (target)

```text
crates/
  runtime/     # Vulkan device, queues, shaders, submit
  graph/       # Layer graph, tensor handles
  kernels/     # Shader metadata + dispatch builders
  tune/        # Autotune CLI + search + profile DB
  gguf/        # Loader + tokenizer (subset)
  serve/       # HTTP (later)
  media/       # Phase 6: safetensors, image/audio I/O, samplers
```

Start monolithic; split crates when `tune` and `runtime` fight for compile time.

---

## Risk register (solo)

| Risk | Mitigation |
|------|------------|
| Scope explosion | One arch family (Qwen3), one quant mix until M9 |
| MoE adds routing/indexing bugs before the first token works | Bring up dense Qwen3-8B first (same attention + tokenizer); compare per-layer expert ids against llama.cpp |
| **Wedge doesn't exist at batch 1** (PCIe < CPU DRAM bandwidth) | M2b numbers before Phase 3; pick a batched/prefill/multi-tenant scenario; cost-model residency |
| Perf despair vs CUDA | Lead messaging with **VRAM cap** and **AMD** until NVIDIA parity tightens |
| Prefill gap without tensor cores | Accept until Phase 5.1; report decode and prefill separately |
| Autotune busywork | Cap sweep grid; version profiles; CI only on GEMM/GEMV + one attention case |
| AMD wave64 surprises | `requiredSubgroupSize = 32` from M3; dossier records supported range |
| WDDM memory demotion / TDR on Windows | `VK_EXT_memory_budget`; short dispatches; publish benches from Linux too |
| Burnout | Ship M13 wedge before FMHA perfection |
| Driver bugs | Validation layers from M1a; RenderDoc + minimal SPIR-V captures; vendor issue per GPU |
| Phase 6 pulls focus off the LLM wedge | Hard gate on the Phase 4 exit; one modality at a time; M17 baselines before any modality code |
| Diffusion/video models churn faster than one dev can follow | Target model *classes* (DiT, UNet, Whisper) and keep the op set generic; re-pick concrete models at each M17 refresh |
| Conv-heavy VAEs are slow without tuned conv | Implicit-GEMM conv reuses the coopmat GEMM + autotuner; tiled VAE decode bounds memory |

---

## Milestone checklist

Copy to issues or `.task.md` as you go.

- [x] M1 smoke (4090)
- [x] M0 toolchain (git init, Vulkan SDK) + M1a validation layers
- [x] M2 dossier (680M 2026-11-27; 4090 re-run pending)
- [x] M2b wedge feasibility → M13 scenario locked (2026-11-28; CUDA baseline. Vulkan llama.cpp re-run still owed)
- [x] M3 subgroup-32 reduction + GPU timestamps + GLSL toolchain (680M 2026-11-27; 4090 re-run pending)
- [x] M4 GEMM/GEMV, FP16/FP32, spec-constant tiles (4090 2026-11-28; 680M re-run pending)
- [x] M4a autotune v1: `mafic-tune`, profile DB v1 (4090 2026-11-28; 680M pending)
- [x] M4b profile loader (2026-11-28) + M5 roofline (4090: 975 GB/s, 74.7 TFLOP/s measured)
- [x] M6 op set + M6a gemv_q tuning + M7 executor + M8 GGUF/tokenizer: Qwen3-8B and Qwen3-Coder-30B-A3B generate coherent text on the 4090 (2026-11-28)
- [x] M9 parity vs llama.cpp: Qwen3-8B + Qwen3-Coder-30B-A3B, 3 prompts each, all pass on the 4090 (2026-11-28; 680M 8B run pending)
- [x] M10 VRAM budget allocator (2026-11-28: MemoryTracker, VK_EXT_memory_budget, custom allocator)
- [x] M11 block residency (2026-11-28: ResidencyPlan streams 9 expert layers from pinned host memory; 30B runs at a 16 GB cap)
- [x] M12 copy/compute overlap (2026-11-28: transfer-queue copies + timeline semaphores, evenly spread streamed layers; 30B prefill at 16 GB 1196 → 2984 tok/s)
- [x] Multi-sequence batched decode (2026-11-28: n_seq KV regions, prefill_multi / decode_batch, mafic-batched)
- [x] M13 wedge benchmark, **closed 2026-11-29** ([profiling/m13-sweep](../profiling/m13-sweep/README.md)). Built from multi-sequence decode, per-expert residency, f16 KV + 2048-token chunks, async swaps, and the prefill GEMM rewrite. Compared at a matched 16 GB peak against the best fitting llama.cpp CUDA config per row, at any ubatch up to 4096 (`-ncmoe` 14–24). Prefill is **15.0 / 3.14 / 3.02 / 2.01 / 1.66×** at B=1/8/16/32/64 (target ≥ 1.5× met in every row). Decode is **1.51 / 1.31 / 1.23 / 5.3 / 5.1×**; best over all B is 1215 vs 282 tok/s = **4.3×** (target ≥ 1.3× met). Before the GEMM rewrite, llama.cpp at ub 4096 had cut B=64 prefill to 1.03×.
- [x] M14 serve (2026-12-03): `mafic-serve`, OpenAI `/v1/chat/completions` + `/v1/completions` with SSE streaming, chat template from GGUF metadata (minijinja), continuous batching over the session's sequence slots, host sampling
- [x] M15 repro bundle (2026-12-03): `repro/run.sh` / `.\repro\run.ps1` → `mafic-repro`. Models are pinned by HF revision + SHA-256 in `repro/manifest.json`, together with the profile DB and the expected tok/s bands per device slug (4090 recorded, ±15%: the 30B suite drifts up to 12% between sessions). It runs a batched verify + `mafic-batched` × 3 per suite. Tested end to end on Windows; Linux is type-checked only (`cargo check --target x86_64-unknown-linux-gnu`), not yet run. The external-reader exit gate is still open.
- [ ] M16 consumer cards day 1 (retargeted 2026-12-03 from W7800/W7900). **Prep done 2026-12-04, no AMD or Intel run yet.**
  - `repro/run.sh --bringup` does the day-1 checklist in one command: smoke, dossier, tune, validation pass, parity on both paths, then the suites (recording a band).
  - Pipelines check shared memory (SPIR-V reflection with the real spec constants) and subgroup pinning.
  - The GEMV x chunk and the prefill-attention KV tile shrink to fit 32 KiB devices (the 680M).
  - Allocation size is checked. Verified on the 4090 by emulating 32 KiB / 2 GiB limits.
  - **680M done (2026-12-09):** bring-up passed. Parity is 6/6, batched verify is identical, and the dossier, autotune JSON and 8B band are committed; the 30B suites don't fit its 7.4 GiB. It surfaced five portability bugs, all fixed: AMD's truncating f32→f16, a q6k compiler variance, emulated coopmat (now detected), the TDR from one huge submission (now one submission per layer), and CRLF parity prompts. Speed is behind llama.cpp Vulkan on the same chip (pp512 ~70 vs 236, batched tg 0.23–0.93×): there are no int8 kernels without matrix cores (Phase 5 item 7).
  - Owed: a mid-range AMD RDNA card and an Intel Arc. `MAFIC_PREFER_VENDOR` accepts `intel` / `8086` (added 2026-12-08). The W7900 run moves to R4.
- [ ] **Public write-up: our numbers vs CUDA** (added 2026-12-03; write once the M16 numbers are in). One post, linked from the README, for the v1.0 "strangers run your binary without CUDA" signal:
  - **Headline:** the M13 result. Qwen3-30B-A3B under a 16 GB cap vs the best fitting llama.cpp CUDA config per row (prefill 1.66–15×, decode 1.23–5.3×, best decode 4.3×), with charts.
  - **Same binary on other vendors:** M16 rows for the RX 9060 XT 16GB, the Intel Arc and the 680M (8B and 30B-A3B tok/s at each card's real VRAM), next to the 4090.
  - **Method:** matched peak VRAM, how the best llama.cpp config was chosen (`-ncmoe` / ubatch sweep), model hashes, driver versions. Link [profiling/m13-sweep](../profiling/m13-sweep/README.md) and the M15 repro bundle so readers can rerun it.
  - **Honest gaps:** on GPUs without matrix cores (the 680M) we trail llama.cpp Vulkan until the int8 tier lands (Phase 5 item 7); show its numbers next to ours. Full-VRAM prefill still behind CUDA, batched decode at B=8–16 at full VRAM, Linux repro status. Same honesty rule as RESULTS.
  - **Why it matters:** local AI on affordable cards from any vendor, no CUDA install.
  - Publish where local-AI users read (r/LocalLLaMA, Hacker News). The repo must be public with a license first.
- [ ] M17 GenAI baselines + napkin models → targets locked per modality
- [ ] M18 op set v2 (conv, norms, non-causal flash attention, BF16/FP8)
- [ ] M19 loaders v2 (safetensors, non-LLM GGUF, mmproj, LoRA, T5/CLIP tokenizers)
- [ ] M20 vision-language (Qwen-VL)
- [ ] M21 image generation (Flux-class DiT, then SDXL)
- [ ] M22 speech-to-text (Whisper)
- [ ] M23 text-to-speech
- [ ] M24 video generation (Wan-class / LTX)
- [ ] M25 GenAI repro bundle + public bench
