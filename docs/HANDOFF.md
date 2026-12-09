# Handoff — next session

**Date scaffolded:** 2026-11-20  
**Milestone status (2026-11-28):** **M0–M9 closed on the 4090** (M2/M3 on both boxes; M4–M8 680M re-runs pending). **Qwen3-8B and Qwen3-Coder-30B-A3B generate coherent text on our own Vulkan runtime.** **M9 parity vs llama.cpp passes on both models.** Speed work done (decode 0.85× llama.cpp Vulkan). **M10 VRAM budget, M11 residency and M12 copy/compute overlap done** (30B under a 16 GB cap: prefill 2984 tok/s). Multi-sequence batched decode done. **M13 per-expert residency done (2026-11-29):** at 16 GB, B=32 decode 512 tok/s (1.45× llama.cpp CUDA's best batched decode at the cap), B=1 142 (CUDA 109), prefill 2650–3028. **llama.cpp sweep + f16 KV / 2048-token chunks done:** at a matched 16 GB peak we beat the best fitting llama.cpp CUDA config in every row (decode 1.11–3.5×, best over B 2.9×; prefill 1.46–9.8×, ≥ 1.5× except B=64). **Async swaps + multi-column LM head done (uncommitted):** prefill at B ≥ 8 settles the expert pools during decode (B=8 3785 → 4479 tok/s, B=64 1.47× CUDA); 16 GB decode 151/291/339/515/788 at B=1–64. **M13 closed (2026-11-29)** after the prefill GEMM rewrite. Against the best fitting llama.cpp CUDA config per row (any ubatch, up to 4096), prefill is 15.0 / 3.14 / 3.02 / 2.01 / 1.66× and decode 1.51 / 1.31 / 1.23 / 5.3 / 5.1× at B=1/8/16/32/64. Best decode over all B is 1215 vs 282 (4.3×). **M14 serve done (2026-12-03):** `mafic-serve`, an OpenAI-compatible server with streaming and continuous batching. **M15 repro bundle done (2026-12-03):** `repro/run.sh` / `.\repro\run.ps1`. It checks model hashes, verifies batched correctness and compares throughput with the recorded 4090 bands. The 30B at 16 GiB reproduces M13 within −5% to +2%. **M16 prep done (2026-12-04), no AMD hardware run yet:** `repro/run.sh --bringup` runs the whole day-1 checklist, and the 32 KiB shared-memory / 2 GiB allocation limits of the 680M are handled (see "M16 prep" below). **Split-K batched decode done (2026-12-04):** at the 16 GiB cap, decode B=8/16 is now 361/541 tok/s, 1.60× / 1.92× llama.cpp CUDA (see "Split-K batched decode" below). **Int8 MoE GEMV done (2026-12-08):** batched-decode MoE from 5 to 47 tokens reads each expert once per tile of 8 slots; 30B decode at the 16 GiB cap B=8/16 404/644 (1.80× / 2.28× llama.cpp CUDA), full VRAM B=16 613 → ~785 (see "Int8 MoE GEMV" below).

## ▶ Resume here (2026-12-08)

**State.** Everything is committed on `main`, including the project-wide rename to **Mafic** (binaries `mafic-*`, env vars `MAFIC_*`, done by a parallel session on 2026-12-08) and the int8 MoE GEMV. Tests are green (30 test binaries), 30B tensor-core parity passes 3/3, batched verify is in the usual near-tie range. Commits are GPG-signed; signing works non-interactively from Claude's shell, but pushing does not (SSH key refused), so the user pushes. The 4090 repro band predates the int8 GEMV: 30b-16g decode now reads ~1.12–1.19× of it, so re-record it on a quiet session (today's session ran prefill ~9% under the band with either path).

**M16 on the 680M, first run (2026-12-08, mini PC session).** `cargo test` failed in `mafic-kernels --test ops`. Fixed (uncommitted):
- **AMD truncates f32 → f16.** `packHalf2x16` and `f16vec2(...)` round toward zero on the AMD driver (all 12,594 q4k dequant mismatches pointed toward zero); Vulkan leaves this rounding to the implementation. The bias put the tensor-core GEMM ~1% off. New `shaders/f16_round.glsl` (`f16_rne`) rounds to nearest even first, so conversions give the same bits on every vendor. It is applied in `dequant_f16`, `gemm_qcm` A/B staging and the f16 KV writes (`KV_ST` in `kv_type.glsl`).
- **q6k GEMV, NCOL = 1 vs NCOL > 1, differed by a few ulps on AMD** (the compiler rewrote the decode differently per pipeline). The q6k `dq` in `quant.glsl` is now `precise`.
- **The 680M's coopmat is emulated, and it caused a driver reset (TDR).** RDNA2 has no matrix hardware. `gemm_qcm` ran ~190× slower than scalar (8b attn_q at m = 8: 362 ms vs 1.9 ms). The first bring-up's validation step hung after a Windows GPU timeout, because one forward pass is one submission. Two fixes:
  - `Ops::new` times a 64×256×1024 q4k GEMM on both paths, once per device per process (`coopmat_fast` in `ops.rs`), and drops coopmat when it is more than 4× slower than scalar. The 680M measures ~9 ms vs ~0.3 ms. `MAFIC_FORCE_COOPMAT=1` skips the check. On real tensor cores both paths finish within submit overhead, so the check never trips there.
  - `Recorder::flush` submits a recording so far and keeps recording. The session flushes after each layer for calls of more than 64 rows (prefill chunks), and on integrated GPUs for any call of more than 1 row. 680M Qwen3-8B: a 2048-row chunk takes ~0.8 s per layer, a B=32 decode step ~0.9 s. On the 4090 this adds ~35 submits per prefill chunk; decode is unchanged. **Check prefill there.**
  - **GPU waits are finite (done 2026-12-09).** After the reset, the AMD driver never signalled the fence and never reported device loss, so the process spun forever. Every fence and timeline wait now goes through `DeviceContext::wait_fence` / `wait_semaphore`. They fail after `MAFIC_GPU_TIMEOUT` seconds (default 120; the longest real wait seen is ~28 s, a 2048-row prefill chunk on the 680M), with an error that names a hang or TDR and the setting. Device loss gets its own message. Checked with `MAFIC_GPU_TIMEOUT=0.05`: a clean error and exit 1.
- **680M bring-up passed (2026-12-09).** Smoke, dossier, subgroup reduce and validation pass. Batched verify is identical at B=4 and B=8. Parity is 6/6: prompt 3 gets 63/64 top-1 at 0.54× the floor, in both modes. The 8B band is recorded in `repro/manifest.json`: pp ~70 tok/s, tg 15.0 / 17.1 / 16.5 / 33.7 at B=1/8/16/32. The 30B suites are skipped (7.4 GiB). B=8/16 decode barely scales over B=1, and B=32 doubles; worth a look.
  - **Compared with llama.cpp Vulkan on the same chip (b12032 official release, `C:\Users\Zepse\Documents\llama-vulkan-b12032\bin` on the mini PC). It wins everywhere.** pp512 236 vs our ~70, tg128 17.1 vs 15.0. `llama-batched-bench -npp 128 -ntg 128 -npl 1,8,16,32 -c 8192`, pp / tg tok/s:

    | B | Mafic | llama.cpp |
    |---|---|---|
    | 1 | 69.9 / 15.0 | 105.1 / 16.1 |
    | 8 | 69.9 / 17.1 | 220.7 / 52.0 |
    | 16 | 69.3 / 16.5 | 217.8 / 71.4 |
    | 32 | 69.8 / 33.7 | 186.1 / 121.3 |

    llama.cpp also runs without matrix cores here, but uses int8 dot products ("int dot: 1"). Ours falls back to f32 FMAs on dequantized weights, which is compute-bound on this GPU. Forcing the scalar GEMM from 4 rows (`MAFIC_GEMM_MIN=4`) is worse at B=8 (9.5 vs 16.7 tok/s), so the 24-row threshold is not the issue. Decision (2026-12-09): the 680M stays the AMD correctness box, not a speed target. The int8 tier is PLAN Phase 5 item 7, after the discrete M16 runs. The write-up shows llama.cpp's 680M numbers next to ours.
  - **Parity prompt 3 had been failing on this clone because of line endings.** `core.autocrlf=true` checked out `parity/prompt3.txt` with CRLF, so the model was fed `\r\n` and diverged from llama.cpp, while our GPU and CPU reference still agreed with each other. `.gitattributes` now pins `parity/*.txt` to LF.
- **680M autotune done:** `profiles/autotune/amd-radeon-tm-graphics-1681.json`, 44 rows from `--kernel all --grid small` (19 min). GEMV gains over the defaults are 1.02–1.47× (q4k expert down 2.13×). Scalar GEMM gains are 1.25–2.11×, and 128×64 tiles win almost everywhere.
- **Owed on the 4090:**
  - Re-tune `gemv_q_q6k` (its 6 rows in `nvidia-geforce-rtx-4090-2684.json` went stale with the `precise` change): `mafic-tune --kernel gemv_q --grid full`. The other 38 rows still match.
  - Measure prefill and decode against the bands: `f16_rne` adds a few integer ops per staged value in `gemm_qcm`.
  - Re-run parity.
- **Open: intermittent `STATUS_STACK_BUFFER_OVERRUN` in the `ops` test binary on the 680M**, only with parallel tests (1–7 / 25 runs; `--test-threads=1` 0 / 25). No message, no TDR. Not caused by vulkan-1.dll unload, concurrent device create/destroy, concurrent pipeline compiles, or OOB buffer writes (`robustBufferAccess` still crashes); each tried and reverted. Needs a crash dump: WER LocalDumps (admin) or `procdump -e`.

**Today (2026-12-08).**
- **Done.**
  - Commit hygiene: history checked, no `Co-Authored-By` or AI attribution in any commit. A `commit-msg` hook in this clone (`.git/hooks`, not versioned) rejects such trailers; the user's Claude settings block them too.
  - `MAFIC_PREFER_VENDOR` accepts `intel` / `8086` (a discrete Arc wins over an Intel iGPU), for the Arc bring-up.
  - Int8 MoE GEMV (block below): 30B decode at the 16 GiB cap B=8/16 357 → 404 / 527 → 644 (1.80× / 2.28× llama.cpp CUDA), full VRAM B=16 613 → ~785, B=32 986 → 1113.
  - Rename to Mafic (parallel session): binaries, env vars, README; engineering detail moved to `docs/TECHNICAL.md`.
- **Blockers.**
  - **M16 needs hardware this box doesn't have.** The desktop has only the 4090 (i9-14900KF, no iGPU). The mini PC (680M) is not reachable from here: no SSH host configured, and peer Claude sessions all run on the desktop. Either run `.\repro\run.ps1 --bringup --models <dir>` there by hand, or set up SSH / Remote Control so a session can drive it. The RX 9060 XT / Arc B580 are not on hand.
  - **Full-VRAM 30B runs need the GPU to ourselves.** The Blossom `llama-server` (~17.7 GB) had to be stopped; restart it after benchmarking.
  - **Parallel sessions share this working tree.** Today a rename session edited the same files mid-run (and renamed the env vars an A/B run relied on). Run one session per tree, or give side sessions a worktree.
  - **`cargo` is not on the Bash tool's PATH** here (Git Bash from devkitPro). Build from PowerShell, or a Bash build fails silently behind a pipe.
- **Finding: per-card tuning and portability.** A card does **not** need an autotune file to run. `KernelProfiles::load_for` falls back to built-in defaults when `profiles/autotune/<slug>.json` is missing, and unlisted shapes take the nearest row or the default. The 4090 file (44 rows: gemv_q 18, gemv 14, gemm 12) is worth a median **1.08×** over the defaults (max 2.5×, the MoE router GEMM), so an untuned card loses a few percent, and `mafic-tune` (part of `--bringup`) makes its file in minutes. The bigger portability risk is the **constants fixed in code and chosen on the 4090**:
  - `gemm_qcm` tiles (32 × 128, BK 64) and the split-K target (256 workgroups)
  - the int8 GEMV's rows per lane (Q4_K 2, Q6_K 1) and tile of 8 slots
  - the batch thresholds: dense GEMM from 4 rows, int8 MoE from 5, MoE GEMM from 48 (16 without int8)
  
  These apply on every vendor, and AMD (wave64 default, 680M: 32 KiB shared memory, UMA) or Intel may want other values. Plan: let the M16 runs show which constants are off; move those into the autotune profile (as kernel params or thresholds) or derive defaults from vendor and device limits. One build and one set of SPIR-V everywhere, with optional per-card tuning on top; no per-vendor kernel forks unless profiling demands one.

**Recent work, newest first** (details in the named blocks below):
1. **Int8 MoE GEMV** (2026-12-08). `quant_q8` + `gemv_dot_{q4k,q6k}`: x in two int8 planes (q + residual, ~15-bit), weights unpacked once per expert tile of 8 slots, packed 4×8-bit dot products per slot. Tensor-core sessions, 5–47 tokens; MoE GEMM from 48. Full VRAM 30B B=8/16 435 → ~504 / 613 → ~785.
2. **Split-K batched decode.** Dense GEMM from 4 rows, MoE GEMM from 16, split-K for small-m dense tensor-core GEMMs. Full VRAM: 8B B=16 234 → 876 tok/s. Cap: B=8/16 1.60× / 1.92× llama.cpp CUDA.
3. **M16 prep.** Portability guards (shared memory reflected from SPIR-V, subgroup pinning, allocation cap), 32 KiB fallbacks, `--bringup`.
4. **M15 repro bundle.** `repro/`, `mafic-repro`, manifest with model hashes and bands.

**Next, in order:**
1. **M16 on real hardware** (PLAN retargeted it 2026-12-03 to consumer cards; blocked on access, see "Today"): run `.\repro\run.ps1 --bringup --models <dir>` on the 680M, then a mid-range AMD RDNA card (RX 7600 XT / 9060 XT 16GB) and an Intel Arc (B580). Commit the dossier, autotune JSON and band each writes.
   - Unknowns are listed in "M16 prep". Also check the 4090-chosen constants listed in "Finding: per-card tuning" (the 680M has accelerated int8 dot products, so the int8 MoE GEMV runs there too).
2. **MoE batched decode at B=8–16, full VRAM**, continued (see "Int8 MoE GEMV"): 30B B=8 ~504 vs llama.cpp CUDA 885, B=16 ~785 vs 1271. The B=8 step is ~14.2 ms: gate|up int8 GEMV 4.7 ms (~600 GB/s of unique expert bytes; bound by x loads from L1), down 3.2 ms, the rest (attention, dense GEMMs, norms) ~6 ms.
3. **Session drift.**
   - 30B repro sessions vary by up to 12% (tolerance raised to ±15%).
   - New lead: the driver sometimes reports an 11.27 GiB VK_EXT_memory_budget with the 30B loaded at full VRAM, so `memory_check` aborts multi-row full-VRAM `mafic-batched` runs. Workaround: one `--npl` per process.
   - Log the budget and `nvidia-smi -q -d PERFORMANCE,CLOCK` during runs.
4. **Owed for the Phase 4 exit gate:** a real Linux run of `repro/run.sh`, and an external reader.
5. **After M16, per PLAN:** the public write-up (our numbers vs CUDA), then speculative decoding for batch-1 on budget cards.

**What runs now:**

```text
cargo build --release --workspace
target/release/mafic-run --model <Qwen3 GGUF> --prompt "..." [-n 64] [--chat] [--ids] [--top 5]
target/release/mafic-tokenize <model.gguf> "<text>"       # ids; matches llama-tokenize
target/release/mafic-gguf-dump <model.gguf>                 # metadata + tensor types
target/release/mafic-roofline                               # M5 peaks + % of roof
target/release/mafic-tune --kernel gemv_q                   # M6a quantized GEMV tuning
target/release/mafic-serve --model <GGUF> [--port 8080] [--parallel 4] [--ctx 4096] [--vram-budget 16G]   # M14 OpenAI server
.\repro\run.ps1 --models <dir> [--suite 8b|30b-16g] [--runs 3] [--skip-tests]   # M15 repro (run.sh on Linux)
.\repro\run.ps1 --bringup --models <dir> [--skip-tune]                           # M16 new-device bring-up
cargo test --release --workspace                                 # all CPU-reference tests
```

M8-era snapshot (2026-11-28; current numbers are in the repro bands and RESULTS):

| Model (Q4_K_M, 4090) | Decode (short ctx) | Prefill (552 tok) | llama.cpp CUDA |
|---|---|---|---|
| Qwen3-8B | 90 tok/s (111 GPU) | 197 tok/s | — |
| Qwen3-Coder-30B-A3B | 128 tok/s (182 GPU) | 346 tok/s | tg 252, pp512 9613 |

**Per milestone (details in RESULTS):**

- **M4b** `kernels::profile::KernelProfiles`: exact → nearest (log-distance) → default; stale rows (fingerprint/`spv_hash`) dropped. `mafic-matmul --tuned`.
- **M5** `mafic-roofline`: measured 975 GB/s, 74.7 TFLOP/s FP32. GEMV 88–100% of the memory roof on big shapes; GEMM 13–37% of FP32 peak.
- **M6** ops (`crates/kernels/src/ops.rs`, shaders in `crates/runtime/shaders/`): batched quant GEMV (F32/Q4_K/Q6_K, MoE expert indirection), get_rows, dequant→f16, RMS/QK norm, NeoX RoPE (host f64 cos/sin table), naive causal GQA attention, MoE route (softmax/top-k/renorm), SwiGLU, add, MoE combine. `tests/ops.rs` checks each vs CPU; Q4_K/Q6_K CPU dequant ported from ggml.
- **M6a** `gemv_q` rows in the profile (18 shapes of both models); `Ops::with_profile` builds one pipeline per distinct (type, config).
- **M7** `crates/graph`: `Model::load` (one device buffer per tensor, streamed reads, no mmap), `Session::forward` records the whole model into one command buffer per call; KV cache `[ctx][kv_heads][head_dim]` f32; runtime `exec.rs` (Pipeline, DescriptorArena with reset, Recorder, buffer ranges).
- **M8** GGUF reader (`crates/gguf`), byte-level BPE tokenizer with the qwen2 pre-tokenizer (lookahead emulated) — **matches llama-tokenize on 8 test strings** (specials, code, CJK/emoji, whitespace). Greedy CLI with streaming, Qwen chat format (empty think block only when the GGUF template has `<think>`; Qwen3-Coder has none).

**M9 parity (done 2026-11-28).** `parity/run.sh <model> <cuda_port> <cpu_port> [--cpu]` over 3 fixed prompts × 64 tokens. It needs two `llama-server` instances of the model: CUDA `-ngl 99` and CPU `-ngl 0`. For the 30B, which cannot share VRAM with us, run `PHASE=fetch` with the servers up, stop them, then run `PHASE=check`. The comparison is teacher-forced on llama.cpp CUDA's greedy tokens:
- **GPU vs our f64 CPU reference** (`graph::reference`, `--cpu`): per-layer hidden states, MoE expert sets (9168/9168) and logits (max |Δ| 1e-4) are exact.
- **vs llama.cpp**: within 0.31–1.12× of llama.cpp's own CUDA-vs-CPU spread; every top-1 flip is a near-tie.
- Strict free-running 64-token identity isn't achievable against llama.cpp: its activations are quantized. See PLAN change 10.
- Results are in RESULTS.

**M10 VRAM budget (done 2026-11-28).** `mafic_runtime::memory`:
- **Accounting.** Every `DeviceBuffer` (and any host-visible buffer that lands in the ReBAR window) reserves its size against `ctx.memory` (`MemoryTracker`) before `vkAllocateMemory`, tagged by `MemClass`: weights, kv, activations, staging, other. Drop releases it.
- **Over budget = error.** The message carries a per-class breakdown, so there is never a silent OOM. `Model::load` checks the total weight size first and fails in 0.2 s, not after reading 16 GB.
- **Budget source.** `MAFIC_VRAM_BUDGET=16G`, `mafic-run --vram-budget 16G`, or `ctx.memory.set_budget`. The default is what `VK_EXT_memory_budget` reports as available at startup (now enabled on the device).
- **Overcommit check.** `ctx.memory_check()` errors if the driver's heap usage exceeds its budget (the WDDM demotion condition). It runs after session setup and after `--bench`. `ctx.memory_report()` prints our usage vs the driver's.
- **Accuracy.** Our accounting matches the driver within 0.02 GiB (8B: 6.17 vs 6.19 GiB; 30B: 18.38 vs 18.39 GiB).
- **Allocator: custom, not `gpu-allocator`.** There are few large allocations (about 640 for the 30B), and M11 needs a fixed-size slot pool.

**M11 block residency (done 2026-11-28).** Qwen3-Coder-30B-A3B runs under `--vram-budget 16G`.
- **Plan.** `ResidencyPlan` (model.rs) keeps everything resident except the fewest MoE expert layers needed to fit the weights plus `Session::vram_estimate` (KV, scratch) plus 2 slots. It picks the largest layers first; the Q6_K-down layers are bigger. At ctx 4096: 9 of 48 layers stream, with 3.28 GiB in pinned host memory (`HostBuffer::pinned`), 13.99 GiB resident, and 2 × 373.5 MiB VRAM slots. VRAM total is 15.82 of 16.00 GiB.
- **Per-call choice.** For a chunk of t tokens with t·k < E/2, the GEMV binds the pinned buffer directly, so only the routed experts cross PCIe. That covers batch-1 decode and works with the reusable decode command buffer. Otherwise the layer is copied into a slot (`rec.copy`, compute queue) and the GEMM reads VRAM.
- **Correctness.** Parity 3/3 under the cap; the numbers are identical to uncapped. Exact vs the CPU reference with `--no-coopmat --cpu --vram-budget 16G`: 7968/7968 expert sets, logits within 1e-4.
- **Speed at the cap.** Prefill (498 tok, warm) **1196 tok/s** (llama.cpp Vulkan at `-ncmoe 10` ~850–920, CUDA ~1670). The copies are 275 ms of a 416 ms chunk (~12 GB/s on the compute queue). Batch-1 decode is **34 tok/s**, since zero-copy shader reads of pinned memory reach only ~9.5 GB/s (llama.cpp Vulkan 50, CUDA 109).

**M12 copy/compute overlap (done 2026-11-28).**
- **Mechanism.** Streamed expert layers copy into the two VRAM slots on the **dedicated transfer queue** (`CopyQueue`, ~23.5 GB/s) instead of the compute queue. The compute command buffer splits at each streamed layer (`Recorder::split`). Segment i waits on the copy timeline for its layer, and copy job i waits on the compute timeline for the segment that last read its slot. Slots and pinned buffers are CONCURRENT between the two queue families; timeline semaphores are now a required feature.
- **Plan change.** `ResidencyPlan` now spreads the streamed layers evenly (e.g. 2, 8, 13, …, 45), so each copy has several layers of compute to hide behind.
- **Prefill at the 16 GB cap: 1196 → 2984 tok/s** (498 tokens, warm), 90% of uncapped (3329). Serially it would be ~150 ms compute + ~143 ms copy; the measured chunk is 167 ms. That's 1.8× llama.cpp CUDA (~1670) and ~3.3× Vulkan (~900) at the same cap, above M13's ≥1.5× prefill target.
- **Correctness.** Parity 3/3 under the cap, validation-clean. `--no-coopmat --cpu` stays exact: 7968/7968 expert sets.
- **Batch-1 decode at the cap: still 34 tok/s.** `mafic-roofline --pinned` measures shader reads of pinned memory at **13.8 GB/s** at best (the GEMV gets ~9.5), against 23.5 GB/s on the copy engine. A shader-side gather would reach ~45–50 tok/s at most. The better lever is a VRAM **hot-expert cache** for decode: the two slots (747 MiB) sit idle during decode. Use them as an LRU of (layer, expert) entries managed on the GPU, with the GEMV's expert ids remapped to cache entries. It's not on the M13 headline path.

**Multi-sequence batched decode (done 2026-11-28).**
- **Session.** `SessionConfig.n_seq` independent sequences, each with its own KV region (`[seq][ctx]` rows per layer).
  - Rows carry a position and a KV base (a new `kv_base` input buffer), used by `qk_norm_rope`, `kv_store` and all attention kernels.
  - API: `forward_seq(seq, tokens)`, `prefill_multi(&[(seq, prompt)])` (packs prompts into shared chunks, so streamed layers copy once per chunk) and `decode_batch(&[(seq, token)])`.
  - Attention runs one split-KV dispatch when every row is its own sequence, else one query-block dispatch per sequence run. The LM head gathers the output rows; argmax is per row.
- **Tool and tests.** `mafic-batched` mirrors `llama-batched-bench` (`--npp/--ntg/--npl`, `--vram-budget`). Its `--verify` mode passes: every batched sequence matches running it alone, 8B B=4/8/16 and 30B at the cap B=4/8/32, validation-clean. New op tests cover multi-sequence attention, KV store with bases, per-row argmax, and `qk_norm_rope` vs the separate ops (that test caught a swapped-argument bug).
- **GEMM threshold 8 → 24 rows.** The batched GEMV beats the 64-row GEMM tile for 8–16 rows.
- **Throughput,** 30B, npp 128 / ntg 128, tokens/s:

| B | cap PP | cap TG | full PP | full TG | llama.cpp at cap TG (CUDA / Vulkan) | llama.cpp full TG (CUDA / Vulkan) |
|---|---|---|---|---|---|---|
| 1 | 680 | 28 | 1805 | 180 | 109 / 50 | 239 / 206 |
| 8 | 2676 | 43 | 3884 | 337 | 289 / 175 | 885 / 431 |
| 16 | 2682 | 84 | 3887 | 367 | 353 / 281 | 1271 / 373 |
| 32 | 2675 | 170 | 3850 | 576 | 171 / 100 | 1871 / 483 |

- **What limits it.**
  - **Cap decode is copy-bound.** With 32 × 257-token KV, 12 expert layers stream. Each step copies them all (~4.5 GB, ~190 ms) regardless of B, so TG ≈ B / 0.19 s. We tie CUDA at B=32 and beat Vulkan 1.7×. We lose at B=8–16, which touch only ~40–60% of each layer's experts.
  - **Full-VRAM batched decode** lacks a multi-column GEMV (llama.cpp's mmvq reads weights once for up to 8 columns).

(Superseded by per-expert residency below; the whole-layer streaming it describes is gone.)

**M13 per-expert residency (done 2026-11-29).** Replaces M11's whole-layer streaming.
- **Why.** `mafic-route-stats` (new) shows routing is skewed: on real text a layer's top 25% of experts take 70–76% of selections. Calibrating on docs and decoding code at B=16/32, whole-layer streaming touched 673/864 cold experts per step; an adaptive per-expert pool touches 69–182 (RESULTS row).
- **Plan.** `ResidencyPlan` now picks one cold count C for every MoE layer (30B at 16 GB: C = 18–39 of 128, depending on the KV size). Each layer's experts split into a VRAM **pool** (one CONCURRENT buffer per expert tensor) and pinned host entries (C cold + `COLD_SPARES` = 4 free). `Layer.cold: Option<ColdExperts>` holds the host buffers, per-expert strides and the load-time map. Two VRAM slots of one layer's host entries (~73–125 MiB) replace the 2 × 373 MiB layer slots.
- **Kernels.** `emap.glsl`: `gemv_q*` (binding 5) and `gemm_q*`/`gemm_qcm*` grouped (binding 4) take a per-layer expert map (entry = index in the bound weights, bit 31 = cold) and a `use_map` pass push constant. Each MoE projection runs a **hot pass** (bound to the pool) and a **cold pass** (bound to the host buffers, read in place, or to the slot they were copied into). Workgroups of the other pass exit, so there are no divergent two-buffer loads. Host API: `Ops::gemv_mapped` / `gemm_q_mapped` with `EMap { map, pass }`; the old functions are unchanged. Test: `moe_expert_map_two_passes` (hot + cold == unmapped, bit-exact, GEMV + both GEMM paths).
- **Session.** Chunks of ≥ 256 tokens (`COPY_MIN_TOKENS`, env `MAFIC_COPY_MIN`) copy each partial layer's host entries into a slot on the transfer queue (M12 split/timeline machinery, now one job per MoE layer). Shorter chunks (all decode up to B=64+) read cold experts in place. Routed ids are logged per call into `route_ids`. `observe` decays the per-expert scores ×0.9 per call and adds the selections. `rebalance` swaps up to 64 experts per call (env `MAFIC_PROMOTE`, 0 = off; per layer ≤ its free entries) whose score beats the weakest pool expert by > 1: D2H victim → spare, then H2D promoted → pool on the copy queue, then the maps are rewritten. `settle` repeats rounds after each prefill (the prompt's routing seeds the pools). Stats: `Session.res_stats`, shown as the `swaps` column of `mafic-batched`.
- **Correctness.** Parity 3/3 at 16 GB. `--no-coopmat --cpu` is exact under the cap (7968/7968 expert sets, logits ≤ 1e-4). Batched `--verify` at B=4/16/32 matches running alone, validation-clean. `cargo test` is green. gemv_q was re-tuned (the shader hash changed).
- **Speed at 16 GB** (npp 128 / ntg 128, max B=32): TG **142 / 263 / 309 / 512** at B=1/8/16/32 (was 28/43/84/170; llama.cpp CUDA 109/289/353/171). TG at B=64 (64-sequence config) is **618**. Prefill: batched ~2650, single 491-token prompt 3028 (M12 2984). **B=32 TG is 1.45× llama.cpp CUDA's best batched decode at the cap and prefill is 1.6–1.8× CUDA, so both M13 targets are met pending the llama.cpp sweep.** We still lose at B=8–16 (0.88–0.91× CUDA).

**llama.cpp sweep at the cap (done 2026-11-29).** Results and logs are in [profiling/m13-sweep/README.md](../profiling/m13-sweep/README.md).
- **Fairness rule.** A config counts only if its nvidia-smi peak is ≤ ours (15.9–16.0 GiB). With the 64-sequence context, llama.cpp CUDA needs `-ncmoe 14` (ub 512), 16 (ub 1024) or 18 (ub 2048). The old `-ncmoe 10` baseline peaks at 17.4 GiB and doesn't fit. Default threads (24) are as good as any; ubatch is the big lever for its prefill.
- **Decode:** ours 132/240/279/430/620 at B=1/8/16/32/64 vs best fitting CUDA 95/225/282/147/237. Best over B is 2.2×; we tie at B=8–16.
- **Prefill:** ours (chunk 512/1024/2048, new `mafic-batched --batch N`) beats CUDA's best fitting ub by 7.9×/1.83× at B=1/8 but only 1.28–1.34× at B ≥ 16. llama.cpp's ub 2048 amortizes moving CPU-held experts to the GPU just like our slot copies.
- **M13 status.** The decode target is met. The prefill ≥ 1.5× target holds for single prompts and small batches, not for large multi-prompt prefill, so M13 stays open.

**f16 KV + chunk-independent scratch (done 2026-11-29).**
- **f16 KV.** `kv_type.glsl` + `*_f16.comp` wrappers around shared bodies (`kv_store`, `qk_norm_rope`, `attention`, `attn_split`, `attn_prefill` are now `.glsl` bodies with f32 and f16 `.comp` variants). `Ops::enable_kv_f16` swaps those five pipelines, and `ops.kv_bytes()` gives the element size. The device enables `storageBuffer16BitAccess` + `shaderFloat16` when supported (`ctx.storage_f16`). `SessionConfig.kv_f16` defaults to on. parity/batched turn it off with `--no-coopmat` (exact path), and batched has `--kv-f32`. Tests: `kv_store_f16`, plus the attention cases over an f16 cache.
- **Scratch.** `Ops::attention_scratch_session` sizes split-KV scratch for max(n_seq, 15) rows (the only callers of the split path), not `max_batch` rows (1.1 GB at 2048). The MoE FFN runs in sub-chunks of ≤ `MOE_CHUNK` = 2048 rows (env `MAFIC_MOE_CHUNK`; smaller re-reads expert weights per sub-chunk and is slower). `ScratchSizes` feeds both `vram_estimate` and `Session::new`. The default `max_batch` is now 2048 (`mafic-batched --batch`, default 2048).
- **Correctness.** Exact parity is unchanged with `MAFIC_MOE_CHUNK=64` (sub-chunking forced). Tensor-core + f16 KV parity is 3/3 at the cap, within llama.cpp's floor. Batched verify is identical at B ≤ 16. B=64 is 58/64, near-tie flips from token 8+; the old settings give 61/64.
- **Result** (64 sequences, peak 15.92 GiB, 28 cold, was 39–48), vs the best fitting llama.cpp CUDA:
  - Decode: 134/269/314/518/797 at B=1/8/16/32/64 (1.41/1.20/1.11/3.5/3.4×; best over B 2.9×).
  - Prefill: 1446/3983/4811/4855/4926 (9.8/2.31/1.75/1.50/1.46×).
  - Single 491-token prompt: 3298 tok/s at the cap.
  - Every row now wins, and prefill is ≥ 1.5× except B=64 at 1.46×. Details: [profiling/m13-sweep/README.md](../profiling/m13-sweep/README.md).

**Async expert swaps (done 2026-11-29, uncommitted).**
- **Pipeline.** A swap batch now runs in two stages on the transfer queue, each overlapping the following forward calls; `Session::swap_step` runs after every call and never waits.
  1. **Evicting:** victims are copied pool → spare host entry with the maps unchanged (compute and the copy both only read the pool entry).
  2. **Filling:** once 1 landed, victims are remapped to their host copies, then the promoted experts are copied host → the freed pool entries, which no map points to.
  3. Once 2 landed, the promoted experts are remapped to the pool and the next batch is planned.
  - Maps are only written between calls, while the compute queue is idle. Prefill slot copies may read a spare entry mid-eviction, but no map points to it yet.
- **CopyQueue.** `begin()` (which waited for every earlier copy) is gone. `submit` reuses a command buffer only once the timeline passed its last signal, else allocates one. `Timeline::reached()` reads the counter without blocking.
- **Settle after prefill.** Prefills of ≥ `ASYNC_SETTLE_MIN_SEQS` = 8 sequences settle asynchronously: unlimited batches advanced by the decode steps, so `prefill_multi` returns at once. Smaller prefills, including every `forward_seq`, still settle before returning. A settle stage is ~30 ms of copies: a B ≥ 8 step hides one per step, but B=1 steps (~7 ms) would decode dozens of steps on unsettled pools (TG 137 → 125). `MAFIC_SYNC_SETTLE=1/0` forces either.
- **Result** (30B, 16 GB, same config as the f16 row; log `profiling/m13-sweep/ours16-async.txt`):
  - Prefill: 1357/4499/4950/4909/4961 at B=1/8/16/32/64 (sync settle in the same session: 1373/3785/4589/4612/4692). vs CUDA's best fitting: 9.2/2.61/1.80/1.51/1.47×.
  - Decode: 136/267/308/502/768, unchanged within run-to-run noise (±2–3% across today's runs). Swap host time per row is 31–41 ms, down from 68–290. Decode swap cost was only ~1–4% of TG to begin with.
  - Swaps off (`MAFIC_PROMOTE=0`) for reference: TG 31/59/83/91/152, so swaps are essential, just cheap.
- **Correctness.** Exact parity (`--no-coopmat --cpu`) under the cap is unchanged: 7968/7968 expert sets, logits ≤ 1e-4. Tensor-core parity is 3/3 under the cap. Batched verify is identical at B=4/8/16. B=32 has 29/32 identical, with the same 3 near-tie flips with swaps off (an f16 path effect, not swaps). `cargo test` is green.

**4096-token chunks + llama.cpp ub 4096 (2026-11-29; we don't adopt 4096).**
- **Ours.** On the current build at the cap, `--batch 4096` gives B=64 prefill 5099 tok/s against 5190 at 2048 (logs `ours16-mc-b{2048,4096}.txt`). The 4096 run keeps 29 experts per layer cold instead of 28, and decode is the same. Adding `MAFIC_MOE_CHUNK=4096` gave +2.4% in an earlier short-context test. Prefill at B ≥ 16 levels off at about 5200 tok/s, so the limit is `gemm_qcm` speed, not chunk size.
- **llama.cpp CUDA at `-b/-ub 4096`.** ncmoe 20 peaks at 16.54 GiB (doesn't fit), ncmoe 22 at 15.84 GiB, ncmoe 24 at 15.16 GiB. Its best fitting prefill rises from 3246 to **4167** at B=32 and from 3364 to **5039** at B=64. Its decode at ub 4096 is only 163 tok/s at B=64.
- **Ratios now** (ours vs the best fitting llama.cpp config per row at any ub):
  - Prefill 1404/4692/5233/5173/5190 at B=1/8/16/32/64 = 9.5/2.72/1.90/**1.24/1.03×**.
  - Decode 142/293/344/521/796 = 1.49/1.30/1.22/3.5/3.4×.
- **What it means.** We are still ahead in every row, but B=64 prefill is essentially a tie against ub 4096 (its two runs gave 4671 and 5039). The ≥ 1.5× prefill target holds only at B ≤ 16. Details: [profiling/m13-sweep/README.md](../profiling/m13-sweep/README.md).

**Multi-column GEMV (done 2026-11-29, uncommitted; only the LM head uses it).**
- **Profile first.** New `mafic-batched --profile` (per-dispatch GPU time of 4 decode steps per B, `Session::profile_batch`). At full VRAM every GEMV scales linearly with B: dense q/k/v/o 0.97 → 4.4 → 8.4 ms at B=1/8/16, LM head 0.28 → 2.34 → 4.44 ms, MoE linear in slots.
- **Kernel.** `gemv_q.glsl` and `gemv_q_q4k.comp` take `NCOL` (spec constant 2) and push constants `cols`, `grouped`. `gemv_cols.glsl` picks a workgroup's columns: NCOL consecutive columns (dense), or a tile of slots routed to one expert (grouped, from `moe_group` with tile height NCOL). x is staged per column, at 8 KiB of shared memory each, so `GEMV_NCOL` = 4. Per (row, column) the arithmetic is unchanged, so results are bit-identical to one column per workgroup (test `gemv_multi_column_matches_single`: F32/Q4_K/Q6_K × k 512/768 × plain/RMS-norm/SwiGLU, dense and grouped with hot/cold passes). Ops API: `gemv_cols(…, multi)`, `gemv_grouped`, `moe_group_gemv`. `gemv_mapped` goes multi-column only for dense weights ≥ `GEMV_MULTI_MIN_BYTES` (128 MiB), which means the LM head.
- **Why only the LM head.** B=8 full VRAM, per step: the LM head (255 MB, beyond L2) drops 2.34 → 1.05 ms. But the L2-resident dense projections go 6.2 → 8.3 ms and the expert-grouped MoE GEMVs 12.8 → 15.1 ms (NCOL=2: about break-even). Per-column GEMVs at B ≥ 8 are bound by ALU and latency, not weight bytes: the kernel still unpacks each weight once per column, and 32 KiB of shared memory per workgroup cuts occupancy. Winning there needs weights unpacked once for all columns. llama.cpp's mmvq does that with int8-quantized x and integer dot products, which would give up the exact f32 path.
- **Result.** B=8 step 24.2 → 22.8 ms, B=16 44.8 → 42.0 ms (full VRAM). At 16 GB (log `ours16-async-mc.txt`), TG 151/291/339/515/788 at B=1/8/16/32/64 (was 136/267/308/502/768; B=1 also gains from the gemv_q re-tune). Prefill is unchanged (4479–4989). gemv_q was re-tuned (shader hash changed). Exact and tensor-core parity under the cap pass, batched verify is identical at B ≤ 16, and `cargo test` is green.

**Next.**
1. ~~Prefill GEMM speed~~ ✓ (see "Prefill GEMM" below). **M13 re-measured and closed (2026-11-29).** Logs: `profiling/m13-sweep/ours16-gemm-r{1,2}.txt`, `-verify.txt`, `-bench.txt`.
   - At the 16 GB cap (64-sequence config, 28 cold), two runs: PP 2234/5416/8356/8320/8348 and 2206/5423/8305/8440/8374 at B=1/8/16/32/64. TG 143/298/346/777/1212.
   - Against the best fitting llama.cpp CUDA per row (148/1727/2756/4167/5039 PP, 95/225/282/147/237 TG): prefill **15.0 / 3.14 / 3.02 / 2.01 / 1.66×**, decode **1.51 / 1.31 / 1.23 / 5.3 / 5.1×**. Best decode over all B: 1215 vs 282 = 4.3×.
   - The ≥ 1.5× prefill target and the ≥ 1.3× best-decode target are met in every row.
   - Correctness: batched verify B=8 8/8, B=32 29/32, B=64 58/64, the same near-tie flips as before the GEMM change. B ≥ 32 decode now runs the tensor-core GEMM path.
   - A single 546-token prompt at the cap (18 cold): **4060 tok/s** (was 3298 at 491 tokens). An 841-token prompt: 5027.
2. ~~M14 serve~~ ✓ (see "M14 `serve`" below). ~~M15 repro bundle~~ ✓ (see "M15 repro bundle" below). **M16 AMD day 1**: prep is done (see "M16 prep" below). What remains needs AMD hardware: run `.\repro\run.ps1 --bringup` on the 680M, then on a mid-range AMD RDNA card and an Intel Arc (M16 was retargeted 2026-12-03; the W7900 moves to R4), and commit the profiles and bands it writes. Still owed for the Phase 4 exit gate: an actual Linux run of `repro/run.sh`, and an external reader. Serve follow-ups are listed in the M14 block. The biggest one for the wedge is a shared KV pool, so that unused context doesn't push experts to host memory under the cap. The remaining gap at full VRAM is MoE batched decode at B=8–16 vs llama.cpp CUDA (item 3).
3. ~~Batched-decode GEMV that unpacks weights once for several columns~~: the dense part is done another way (see "Split-K batched decode" below).
   - **Dense projections were the problem:** 8.4 ms of a 22 ms 30B B=8 step, against a ~0.8 ms bandwidth floor. They now run on the split-K tensor-core GEMM from 4 rows.
   - **Still open: MoE experts at B=8–16, full VRAM.** The per-slot GEMV is at ~80% of a per-slot bandwidth floor, but it reads each expert once per slot, where llama.cpp reads it once per expert.
   - 30B full VRAM: B=8 430 vs llama.cpp CUDA 885; B=16 615 vs 1271.
   - Candidates: a GEMV over all of an expert's slots (int8 x + dot products, like llama.cpp's mmvq), or 8-row grouped GEMM tiles.

**Prefill GEMM (done 2026-11-29).** `gemm_qcm.glsl` rewritten. New `mafic-gemmq` times the prefill GEMM shapes of both models (dense and MoE-grouped, m = 512, checked against the scalar FP32 GEMM).
- **Kernel.** 32 × 128 tiles for dense and grouped. 64-row tiles with the new pipeline ran at ~17 TFLOP/s, probably register spills. BK 64, so 4 k-steps per slab. Pipeline: store the packed f16 slab to shared memory → barrier → issue the next slab's global loads → MMAs → convert the raw next slab to packed f16 in registers, so the dequant ALU overlaps the tensor cores → barrier. Shared tiles hold `f16vec2` with rows padded to 72 values, which avoids bank conflicts: unpadded, dense ran at 17 TFLOP/s. Q4_K reads one 32-byte qs chunk per row, two threads × uvec4. Q6_K reads 16-byte ql/qh runs (5 words + funnel shift; 210-byte blocks). The epilogue goes through a 16 × 16 staging area per subgroup instead of a 32 KiB C tile. Same f16 rounding of A and B as before (rel err vs FP32 GEMM 2.0e-4 → 2.0e-4).
- **GEMM** (4090, m = 512): dense Q4_K 37–41 → **73–82 TFLOP/s**, Q6_K down 34 → 55, 8B k/v (n = 1024) 11–13 → 42–50, MoE grouped gate+up 25 → 52, down Q4_K/Q6_K 27/18 → 51/33. All 12 shapes 9.7 → 4.7 ms. The f16 × f16 → f32 tensor peak is ~165 TFLOP/s, so headroom remains.
- **End to end:** 498-token prompt prefill: 8B 2318 → **4319 tok/s**, 30B 3329 → **5969** (llama.cpp CUDA 9613, Vulkan 5061). At 16 GB, npp 128 / ntg 128, 64-seq config, 28 cold (log `profiling/m13-sweep/ours16-gemm.txt`): PP 2259 / 5451 / **8464 / 8340 / 8388** at B=1/8/16/32/64 (was 1404 / 4692 / 5233 / 5173 / 5190; llama.cpp CUDA best fitting at ub 4096: 5039 at B=64 → **1.66×**). B ≥ 24 batched decode also runs the GEMM: TG B=32/64 515 → **783**, 788 → **1214**.
- **Correctness.** Op tests green (`gemm_q_dense_and_grouped`, expert-map two passes). Tensor-core parity `--cpu` passes 3/3 on the 8B and on the 30B. The exact path (`--no-coopmat`) doesn't use this shader.
- **Next for prefill:** Q6_K staging (55 vs 80 TFLOP/s dense), fuller MoE tiles (grouped 51 TFLOP/s), and small-N shapes (30B attn_k 27 TFLOP/s: only 4 × 16 workgroups; split-K would fill the GPU).

**Q6_K GEMM staging + MoE tile probes (2026-12-03, uncommitted).** All numbers are `mafic-gemmq --m 2048` on an idle GPU.
- **Cause.** The weight loads, not the ALU work or the 2-byte block alignment, limit Q6_K. Without the weight loads it runs at 76 TFLOP/s; with forced aligned loads it's unchanged.
- **Change.** The two 64-value slabs of a 128-value half read the same ql/qh bytes (low vs high nibbles, qh bits 0–3 vs 4–7). So each half is now loaded once, with d and the 8 scale bytes in one go. Both slabs are converted together (the second waits in `pb2`), and the next half's loads go out two slabs ahead.
- **Result.** Q6_K dense 55 → **64 TFLOP/s**: 8B ffn_down 3.75 → 3.21 ms, attn_v 55 → 64. MoE down Q6_K 44 → **51–53**. Q4_K is unchanged.
- **End to end.** 8B prefill (846-token prompt, `--bench 5`): 3893 → **4140 tok/s** (+6.4%). The 30B couldn't load at full VRAM today: the WDDM budget was ~11.2 GB once loaded. At `--vram-budget 10G` it's copy-bound and unchanged (2040 vs 2055).
- **Correctness.** Tensor-core parity `--cpu` passes on the 8B. Op tests are green, and the gemmq check passes (rel err 2.1e-4).
- **Tried and dropped: cooperative Q6_K staging.** A warp loads one row's ql/qh/scales as consecutive words, realigns them with a shuffle, and stores them to a 16 KB shared buffer. Output was correct but ran at **36 TFLOP/s**. Occupancy, bank conflicts, the shuffle and load latency were each ruled out separately; the binary was 49 KB against 30 KB.
- **Tried and dropped: skipping all-padding rows in MoE tiles.** Skipping the MMAs of a subgroup whose 16 rows are all padding (partly filled MoE tiles) took **every shape, dense included, to ~16 TFLOP/s**. That held even with a `subgroupAny()` flag: on this driver, coopmat ops must stay out of branches.
- **MoE status.** The benchmark routing fills tiles to 89% at m = 2048 (67% at m = 512). gate+up at 70 TFLOP/s is at that ceiling, and down Q4_K is at ~62. Fuller tiles need variable tile heights.
- **New tool.** `MAFIC_PIPELINE_STATS=1` enables VK_KHR_pipeline_executable_properties and prints each pipeline's driver statistics to stderr: registers, binary size, shared memory. On the 4090:
  - gemm_qcm Q4_K: 92 registers, 31 KB shared.
  - Q6_K: 128 registers, 2 workgroups per SM.

**M14 `serve` (done 2026-12-03).** `crates/serve` builds `mafic-serve`.
- **Routes.** `POST /v1/chat/completions` and `/v1/completions`, both JSON or SSE (`stream`, `stream_options.include_usage`); `GET /v1/models`, `GET /health`; CORS. Request fields: `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `tools`, `chat_template_kwargs` (e.g. `{"enable_thinking": false}`). `n` must be 1. Missing sampling fields take llama-server's defaults (T 0.8, top-k 40, top-p 0.95, min-p 0.05).
- **HTTP** (`http.rs`): hand-written HTTP/1.1, one request per connection (`Connection: close`), thread per connection. SSE events are flushed one at a time, which is why there's no HTTP library.
- **Chat template** (`template.rs`): the GGUF's `tokenizer.chat_template` rendered with minijinja (trim/lstrip blocks, pycompat string methods, `raise_exception`, `strftime_now`), ChatML if absent. OpenAI content parts are flattened, and tool-call `arguments` strings are parsed to objects. Test `gguf_templates_render` renders both Qwen3 templates when `MAFIC_TEST_GGUF` lists the files.
- **Engine** (`engine.rs`). One thread owns the device, model and session.
  - Each request takes a free sequence slot (`--parallel` = `n_seq`) and is prefilled with `forward_seq`. Each step then runs every active slot through `decode_batch` (continuous batching).
  - A lone request uses the new `Session::decode_one(seq, token, want_logits)`: `decode_greedy`'s reusable command buffer, generalized to any slot.
  - Logits come back only when some request samples (`decode_batch_logits` / `last_logits`). Rows are sampled on parallel threads.
  - Stop strings hold back any text tail that could still become one. A client that disconnects frees its slot at the next token.
- **Correctness.** Greedy outputs of 6 prompts are identical run alone and 6-at-once on 4 slots. 8B parity 3/3 after the `decode_greedy` refactor. `cargo test` is green.
- **Speed** (RESULTS row).
  - 8B, 4 × 4096: greedy B=1 131 tok/s end to end (`mafic-run` 136), B=4 190.
  - 30B at 16 GB, 8 × 1100: greedy B=8 216 (batched bench 266).
- **Under the cap, KV is reserved for every slot × ctx up front, and it competes with the expert pool.** 8 × 4096 leaves 39 experts/layer cold instead of 21, and B=8 drops to 128 tok/s. Size `--parallel` × `--ctx` to the workload.
- **Not done yet:**
  - `reasoning_content` split for `<think>` output.
  - Parsing `<tool_call>` text into `tool_calls`; the Coder model emits its XML in `content`.
  - Keep-alive.
  - Prompt (prefix) caching.
  - Chunked prefill: a long prompt stalls the other streams for its whole prefill.
  - GPU-side top-k: host sampling costs 1.75 ms/step at B=8.
  - The first request after an idle stretch is slow while GPU clocks ramp (also seen in `mafic-run --bench`).

**M15 repro bundle (done 2026-12-03).** Reader instructions: [repro/README.md](../repro/README.md).
- **Pieces.**
  - `repro/manifest.json`: models (file, size, SHA-256, HF URL pinned to a revision; both local files match HF's LFS hashes), suites (`mafic-batched` verify + bench arguments), and bands per device slug (the same slug as `profiles/autotune/<slug>.json`).
  - `crates/repro` builds `mafic-repro`. It finds models under `--models` (4 levels deep) and caches hashes in `target/repro-hash-cache.json`. It runs verify, then `--runs` fresh bench processes, takes the median, and judges each row against the band: pass at ≥ (1 − tolerance)×, `high` above (1 + tolerance)×; the 4090 tolerance is 0.15. It writes `repro/out/*.json` (gitignored) and exits 1 on any failure. `--record --host "…"` writes the medians as this device's band.
  - `repro/run.sh` / `run.ps1`: glslc check, `cargo build` + `cargo test`, then the tool.
  - `mafic-batched --json` emits JSON-lines records (`setup` / `row` / `verify`) instead of the table.
- **Suites.**
  - `8b`: Qwen3-8B at full VRAM; verify B=4,8, bench B=1/8/16/32.
  - `30b-16g`: the M13 headline config; verify B=8, bench B=1/8/16/32/64.
- **4090 band** (3 runs, 2026-12-03 local):
  - 30b-16g: PP 2125/5421/8507/8475/8474, TG 136/292/343/755/1172 (M13: 2234/5416/8356/8320/8348, 143/298/346/777/1212).
  - 8b: PP 3646/5038/5043/4973, TG 124/225/239/1104.
  - Peak 15.83 GiB at the cap, 28 experts per layer cold.
- **Checked.** On Windows: the record run, a judge run through `run.ps1` (build + tests + both suites; 8b passed, while 30b failed at the old ±10%: B=1 and B=32 were at 0.88–0.90×), and a 30b-only re-run (0.91–0.95×, passed). Both pass at ±15%. Linux: `cargo check --workspace --all-targets --target x86_64-unknown-linux-gnu` is clean, but **not run on Linux yet** (no distro on this box). **Owed:** run it on the mini PC under Linux, or in WSL with a GPU, and have someone else follow repro/README.
- **Session drift (unexplained).** Two later sessions on the same day ran the 30B suite at 0.88–0.95× of the recorded band in every row, prefill included, while runs within a session agree to ±2%. The 8B suite ran at 0.98–0.99×. The tolerance is therefore ±15%, not ±10%. The cause is not found: candidates are GPU clocks or power state, or desktop and background GPU load (Firefox, Cursor, the Blossom llama-server process). Worth a look with `nvidia-smi -q -d PERFORMANCE,CLOCK` logged during a run. At 0.91× the B=64 prefill ratio vs llama.cpp would be ~1.5×, right at the M13 target.
- PowerShell 5.1 gotcha: `$ErrorActionPreference = "Stop"` plus output redirection turns cargo's stderr into terminating errors, so run.ps1 checks `$LASTEXITCODE` instead.

**Split-K batched decode (done 2026-12-04).** RESULTS row of 2026-12-04.
- **Profile** (30B, full VRAM, B=8, 22.2 ms per step):
  - MoE GEMVs 11.3 ms, at ~80% of the bandwidth floor.
  - Dense projections + LM head ~8.4 ms, against a ~0.8 ms floor: the GEMV unpacks each weight once per column.
  - The tensor-core GEMM was no better at 8 rows, because a 512-wide projection is 4 workgroups (`[4,1,1]`).
- **Split-K.** `gemm_qcm` gets a `ksplit` push constant: workgroup z covers K/ksplit in whole 256-value blocks and writes partials to an 8 MiB `Ops`-owned scratch. `splitk_reduce.comp` then sums the slices in order (deterministic, no float atomics), and barriers follow on both sides. `Ops::ksplit` picks the largest divisor of K/256 that brings the grid to ≥ 256 workgroups (`MAFIC_SPLITK` caps it). It is used for dense tensor-core GEMMs only, decode and prefill alike.
- **Driver trap.** The split variant is a separate pipeline (spec constant `SPLITK`). A runtime `if (ksplit > 1)` in the epilogue writing a second buffer took **every** shape to ~16 TFLOP/s even when not taken, the same failure as branches around the MMAs. Loop bounds from push constants are fine.
- **Thresholds** (session.rs):
  - Dense GEMM from **4** rows (was 24; 2 rows loses). It stays 24 without tensor cores, since the scalar GEMM has no split-K.
  - MoE grouped GEMM from **16** rows (`MOE_GEMM_MIN_TOKENS`; at 8 the per-slot GEMV wins, 430 vs 390), and only when the dense path is a GEMM: the MoE GEMV then reads the explicitly normed `h`.
  - Env: `MAFIC_GEMM_MIN`, `MAFIC_MOE_GEMM_MIN`.
  - `gemm_min_tokens(coopmat)` is public, and batched verify expects identical tokens only below it.
- **Correctness.**
  - New test `gemm_splitk_matches_unsplit`: split vs unsplit ≤ 6.5e-6 relative on all three weight types, so the f16-path flips are not a split-K bug.
  - Tensor-core parity 3/3 on both models; exact 8B parity unchanged (GPU vs CPU ≤ 2e-4).
  - Batched verify on the 8B is identical at B=2–32. On the 30B, B=8 4/8 and B=32 26/32 are identical, with first divergences at tokens 2–30: f16-GEMM vs f32-GEMV near-ties amplified by routing. With split-K off, B=8 gives 7/8, but the split-vs-unsplit test shows only f32 reordering.
- **Speed.** At the 16 GiB cap, decode B=8/16 is 361/541 (1.60× / 1.92× llama.cpp CUDA; was 1.31× / 1.23×). The repro bands were re-recorded. Small-N prefill: 30B attn_k 27 → 58 TFLOP/s.
- **Lead for the session drift.** At full VRAM with the 30B, VK_EXT_memory_budget reports an 11.27 GiB budget against 18.2 GiB of usage, so `memory_check` aborts multi-row `mafic-batched` runs; speed was normal, though. The budget varies by session (22.82 GiB in others). Worth logging next to the drift.

**Int8 MoE GEMV (done 2026-12-08).** RESULTS row of 2026-12-08.
- **Diagnosis.** 30B B=8 full VRAM: the per-slot f32 MoE GEMV cost scaled with slots, not bytes (B=1/2/4/8: 5.1/4.1/3.9/3.6 µs per slot-layer). Routing is concentrated (`mafic-route-stats`: B=8 touches 52% of its slot count in distinct (layer, expert) pairs, B=16 35%), but reading each expert once does not help by itself:
  - Ordering the per-slot workgroups by expert so repeats hit L2: 11.1 → 11.9 ms (dropped).
  - The existing 4-column grouped f32 GEMV: 14.5 ms (it re-unpacks weights and redoes the FMAs per column).
- **Kernels.**
  - `quant_q8.comp`: one workgroup per row. Applies the input transform (RMS norm with weight, or SwiGLU of a fused gate|up row), then per 32 values d = max|v|/127, q = round(v/d), the residual r = round((v/d − q)·254), and Σv. Writes the q plane, then the residual plane, then (d, Σv) pairs. Buffer sizes: `q8_bytes`, `q8_scale_bytes`.
  - `gemv_dot.glsl` (`gemv_dot_q4k/q6k.comp`): columns from `gemv_cols.glsl` (tiles of `DOT_NCOL` = 8 slots of one expert, `moe_group_dot`; residency passes via `emap`). Per item (Q4_K: 64 values, Q6_K: 32), weights are unpacked once to packed int8 (Q6_K's q − 32 by a bit-5 flip and sign extension); per column it does 8 + 8 `dotPacked4x8EXT` per 32 values, combined as 254·Σw·q + Σw·r. No shared memory. Rows per lane: Q4_K 2, Q6_K 1 (`MAFIC_DOT_RPL`).
  - Device: `int_dot4x8` when `shaderIntegerDotProduct` and packed signed 4×8 are accelerated (4090 yes, 680M yes; `MAFIC_NO_DOT4=1` disables).
- **Why the residual plane.** With the q plane alone (llama.cpp's q8_1), the op test error is 0.4–0.7% and parity p1 fails the hidden-state gate: ordinary tokens drift 2–7% from the exact reference by the last layers (f16 path: ~3e-4), and the attention-sink token's ~1185-sized activation, cancelled by the last two layers' MoE, ends 23% off. With both planes: op test 1.4–2.5e-5, p1 hidden 4.75e-3 (f32 path 4.56e-3), expert sets 239/240. It costs ~1 ms per B=8 step (`MAFIC_DOT_XLO=0` to compare).
- **Thresholds** (session.rs): int8 from `MOE_DOT_MIN_TOKENS` = 5 (at 4 the f32 GEMV is ahead, 313 vs 307), MoE GEMM from `MOE_GEMM_MIN_TOKENS_DOT` = 48 when the int8 path is available (B=32 1113 vs 992, B=48 1268 vs 1282, B=64 1393 vs 1565), else 16 as before. Tensor-core sessions only; the exact path keeps the f32 GEMV. Env: `MAFIC_MOE_DOT=0`, `MAFIC_MOE_DOT_MIN`, `MAFIC_MOE_GEMM_MIN`.
- **Correctness.** New op test `gemv_dot_matches_f32` (Q4_K/Q6_K × K 256/768/2048 × plain/RMS norm/SwiGLU, an expert with > 8 slots, hot + cold passes). 30B tensor-core parity 3/3, exact path unchanged. Batched verify, full VRAM: B=4 3/4, B=8 4/8, B=16 12/16, B=32 25/32 identical (near-tie flips, as with the f16 GEMM); 16 GiB B=8 4/8.
- **Next lever.** gate|up (4.7 ms of the B=8 step) is limited by x loads from L1 per (row, column): rows per lane 1 → 2 took it 7.7 → 4.3 ms. Staging the tile's x in shared memory, or more rows per workgroup, is the next try. The non-MoE part of the step is now ~6 ms of ~14.

**M16 prep (2026-12-04, from the 4090; no AMD run yet).** Details: [testing-amd.md § Day 1](testing-amd.md#day-1-one-command-m16).
- **Found by audit.** Two pipelines exceeded the 680M's 32 KiB shared memory. They fit the 4090 (48 KiB) and RDNA3 (64 KiB):
  - `attn_prefill`: 43.5 KiB.
  - The multi-column GEMV (NCOL 4): 32.5 KiB, used for the LM head.
  - Both would have failed pipeline creation on the 680M. Weights were already checked against the 2 GiB allocation cap; scratch and KV buffers were not, but they are far below it.
- **Guards** (`runtime::spv_reflect`, `compute::check_portability`, run on every `Pipeline` / `ComputeKernel`):
  - Shared-memory bytes are reflected from the SPIR-V with the pipeline's spec constants, including `OpSpecConstantOp` array lengths. Over the device limit is an error naming the shader.
  - A shader that uses subgroup ops without pinning `requiredSubgroupSize` is an error (AMD defaults to wave64). Every current pipeline passed the audit.
  - Buffers above min(`maxMemoryAllocationSize`, `maxBufferSize`) fail at allocation with the size.
  - The reflected sizes match hand counts in tests (gemm_qcm 31,360 B, which NVIDIA's pipeline stats report as 31 KB).
- **Fallbacks.** `XCHUNK` (gemv_q spec 3: 2048 → 1024; the Q4_K kernel's 8-blocks-per-chunk constant now derives from it) and `BKV` (attn_prefill spec 0: 32 → 16). `ops::fit_spec` picks the largest that fits and logs the step-down. On the 4090 the spec values are the old constants, so behavior is unchanged. gemv_q was re-tuned, since the SPIR-V hash changed (18 rows had gone stale).
- **Emulation.** `MAFIC_MAX_SHARED=32K MAFIC_MAX_ALLOC=2G`: `cargo test` is green, 8B parity passes 3/3 on the tensor-core path and 3/3 on the exact path (GPU vs CPU ≤ 2e-4), and the 680M fallbacks are logged.
- **Bring-up** (`mafic-repro --bringup`): 16/16 steps pass on the 4090, including 6 × 8B and 6 × 30B parity. Repro after the changes: 8b 0.97–1.01×, 30b-16g 0.94–1.06× of the band.
- **Unknowns for real AMD.**
  - Is the 680M's advertised coopmat fast or emulated? Compare `--no-coopmat` prefill.
  - RDNA2 iGPU UMA behavior of the VRAM budget (device-local heap 7.75 GiB).
  - Whether the `CONCURRENT` slot buffers and the transfer queue behave the same.

**Speed work (2026-11-28).** Decode: 30B 128 → **219 tok/s** (llama.cpp CUDA 252), 8B 90 → 142. Prefill (warm, 498 tokens): 30B 378 → 3329, 8B 256 → 2318. Details are in the RESULTS "Decode speed pass", "Prefill GEMM" and "Prefill attention + tensor cores" rows.
1. ✓ Host overhead 2.3 → 0.15 ms/token: `Session::decode_greedy` records once and resubmits (positions are read from buffers), with GPU argmax and HOST_CACHED readback.
2. ✓ Q4_K GEMV rewrite (`gemv_q_q4k.comp`: lanes split K, x staged in shared memory). Fusions: QK-norm+RoPE+KV store (`qk_norm_rope`), gate|up concatenated at load (`GateUp::Fused`), RMS norm and SwiGLU folded into GEMV input (`ops::XIn`), residual add as GEMV accumulate.
3. ✓ Split-KV attention (`attn_split` + `attn_merge`), so long-context decode holds up: 208 tok/s at ~500 tokens.
4. ✓ Prefill: quantized GEMM (`gemm_q`, scalar) with grouped MoE via `moe_group`, query-block attention (`attn_prefill`), and a **tensor-core GEMM** (`gemm_qcm`, VK_KHR_cooperative_matrix f16→f32) used automatically when the device supports it (`MAFIC_NO_COOPMAT=1` or `SessionConfig.coopmat = false` forces scalar). Warm 498-token prompt: 30B 378 → **3329 tok/s**, 8B 256 → **2318** (llama.cpp 9613). Benchmark with `mafic-run --bench 5`, because cold single runs are about 2× slower. Parity: `--cpu` checks the tensor-core path against llama.cpp's own deviation from the reference; `--no-coopmat --cpu` checks the exact path. **Next for prefill:** double-buffered staging and BK 64 in `gemm_qcm` (it's staging-bound at ~38 TFLOP/s), fuller grouped tiles, tensor-core attention.
5. Remaining decode levers: fuse router+top-k, MoE down+combine, q|k|v concat. `mafic-run --profile` prints per-dispatch GPU time.

After any shader change: re-tune (`mafic-tune --kernel gemv_q --grid full`; stale rows are dropped by spv_hash) and re-run parity.

Re-run `parity/run.sh ... PHASE=check` after each change. The llama.cpp outputs are committed under `parity/out/<model>/`, so `PHASE=check` needs no llama-server.

**llama.cpp Vulkan baseline (done 2026-11-28).** The official b12032 Windows Vulkan release (same commit as the local CUDA build) is in `C:\Users\Zepse\Documents\llama-vulkan-b12032\bin\`; it uses NV_coopmat2.
- **Full VRAM:** 30B pp512 5061 / tg128 258 (CUDA 9613 / 252); 8B pp 9383 / tg 159.
- **Ours vs Vulkan:** 30B decode 219 = 0.85×, prefill 3329 = 0.66×; 8B decode 142 = 0.89×, prefill 2318 = 0.25×. The Phase 2 exit gate (decode within ~2× of llama.cpp Vulkan) is met.
- **At `-ncmoe 10`** (≈ the 16 GB cap): Vulkan decode B=1/8/16/32 = 50/175/281/100 and pp ≈ 850–920, about half of CUDA, so the M13 bar is lower against Vulkan.
- Rows are in RESULTS.

Also owed: re-run M4–M8 on the 680M (the 30B won't fit there; use Qwen3-8B). The Blossom `llama-server` was stopped for these runs (restart it if you need it).

### M4a summary (2026-11-28)

**M4a done on the 4090.** The DB is [profiles/autotune/nvidia-geforce-rtx-4090-2684.json](../profiles/autotune/nvidia-geforce-rtx-4090-2684.json) (26 rows: GEMV 7 shapes + GEMM 6 shapes, × f16/f32). Schema and run line: [strategy/autotuning.md § As implemented](strategy/autotuning.md#as-implemented-m4a-2026-11-28).

- `cargo run --release -p mafic-tune -- --kernel all --grid small` takes ~2 min on the 4090 (GEMV 20 configs, GEMM 142). `--dry-run` lists the grid and shapes. `--grid full` = 42 / 200.
- Every config is checked against the CPU (outputs NaN-poisoned first); 0 failures. Re-running a shape reproduces the winner within 0.5%.
- **GEMM gains 1.14–2.46× over the default tile** (best 27.7 TFLOP/s attn_q at 128×128×8 t8×2; small-N router/KV want 32×32×8 t2×2). **GEMV gains ≤1.26×**: it is already at ~850–980 GB/s on large shapes.
- The M4 "f32 lm_head only 466 GB/s" was a warm-up artifact: with the protocol's 10 warm-ups it is 979 GB/s. The M4 bench binary only does 1 warm-up; trust tune numbers.

M4b followed (see Resume here).

### M4 summary (2026-11-28)

**M4 done on the 4090** (details in [§6](#6-m4--m4a--gemmgemv--autotune-critical-path) and RESULTS):

- Run: `cargo run --release -p mafic-kernels --bin mafic-matmul -- [--kernel gemv|gemm|all] [--wtype f16|f32|all] [--runs K] [--m 512] [--wg N --rows R] [--tile BM,BN,BK,TM,TN] [--skip-lm-head]`. Test: `cargo test --release -p mafic-kernels` (use `--release`: the CPU references are slow in debug).
- All Qwen3-30B-A3B shapes match the CPU (f16 + f32 weights, two configs each, ragged edges); validation-clean.
- GEMV f16 lm_head: **970 GB/s from DRAM (~96% of peak)**, so the "GEMV ≥70% of DRAM BW" exit gate is met on large shapes. GEMM scalar FP32: 12–21 TFLOP/s depending on tile. The best tile varies by shape, which is M4a's job.

(M4a has since been done: see Resume here above.)

### M2b summary (2026-11-28)

M2b is done (Dr Light pause over). Everything is in [RESULTS](../profiling/RESULTS.md) and PLAN:

- **llama.cpp CUDA baseline**, Qwen3-Coder-30B-A3B Q4_K_M on the 4090: full VRAM pp512 9613 / tg 252 t/s. **At a 16 GB cap (`-ncmoe 10`, peak 15.5 GB)**: pp ≈ 1670, decode B=1/8/16/32 = 109/289/353/**171** t/s (B=32 collapses on the CPU experts).
- **M13 locked** ([PLAN M13](PLAN.md#phase-3--residency-wedge-months-610)): Qwen3-30B-A3B under 16 GB, prefill + batched-decode (B=16–32) throughput; expert streaming/caching over the copy engine. Targets ≥1.5× prefill and ≥1.3× the best batched decode. Batch-1 isn't the headline.
- Plan change (tests use Qwen 30B) is applied: [PLAN § Test models](PLAN.md#test-models). M4 GEMV tests use the Qwen3 shapes listed there.

**Still open from M2b:**

1. ~~M4~~ ✓ (see above).
2. ~~**Owed:** re-run the M2b llama.cpp sweep with a **Vulkan** llama.cpp build~~ (done 2026-11-28, see Resume here) (like-for-like baseline; only the CUDA build exists locally, in `C:\Users\Zepse\Documents\Blossom\Brains\runtime\`). Same commands:
   ```bash
   llama-bench.exe -m <model> -ngl 99 -ncmoe 0,4,7,10,14,48 -p 512 -n 128 -r 2 -o md
   llama-batched-bench.exe -m <model> -ngl 99 -ncmoe 10 -c 16384 -npp 128 -ntg 128 -npl 1,8,16,32
   ```
3. Before benchmarking on the 4090, check `nvidia-smi`: Blossom's `llama-server.exe` holds ~18 GB of VRAM when running. It was stopped for the 2026-11-28 runs.

### 4090 numbers from 2026-11-27 (also in RESULTS)

- `mafic-dossier` → [profiles/device/nvidia-geforce-rtx-4090-2684.json](../profiles/device/nvidia-geforce-rtx-4090-2684.json): driver 610.60, API 1.4.341, subgroup 32..=32, ReBAR, 23.6 GiB VRAM, dedicated transfer families. All 13 checks pass.
- `mafic-reduce` (validation on, 0 issues): sums match, sg=32 pinned. Only 7–24 GB/s because `HostBuffer` lives in system RAM, so the GPU reads over PCIe (wg 1024 ≈ 24 GB/s ≈ the PCIe link).
- **New `mafic-pcie`** (`cargo run --release -p mafic-runtime --bin mafic-pcie -- [--mib N] [--runs K]`), 256 MiB, validation-clean, round-trip verified:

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
| M1 compute smoke | `cargo run -p mafic-runtime --bin mafic-smoke` |
| Vector-add shader | [crates/runtime/shaders/vector_add.wgsl](../crates/runtime/shaders/vector_add.wgsl), built by naga in `build.rs` (`vector_add.comp` is an unused GLSL reference) |
| Strategy docs | [VISION.md](../VISION.md), [PLAN.md](PLAN.md), [strategy/](strategy/) |
| M2b PCIe probe | `cargo run --release -p mafic-runtime --bin mafic-pcie` |
| M4 kernels | GLSL in [crates/runtime/shaders/](../crates/runtime/shaders/) (`gemv.glsl`, `gemm.glsl` + `*_f16.comp` / `*_f32.comp` variant wrappers); host code, CPU references and Qwen3 shapes in [crates/kernels/](../crates/kernels/); bench bin `mafic-matmul` |
| M6–M8 inference | ops in `crates/kernels/src/ops.rs`; GGUF + tokenizer in `crates/gguf`; model + executor + `mafic-run` in `crates/graph` |
| M14 server | `crates/serve` (`mafic-serve`): HTTP, chat template, engine, sampler |
| M15 repro | `repro/` (manifest, run.sh/run.ps1, README) + `crates/repro` (`mafic-repro`) |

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
- [x] Enable `VK_LAYER_KHRONOS_validation` + debug-utils messenger behind `MAFIC_VALIDATION=1` ([crates/runtime/src/debug.rs](../crates/runtime/src/debug.rs)). Smoke counts validation warnings/errors (including teardown leak reports) and exits non-zero if any. Falls back with a warning when the layer isn't installed.
- [x] `$env:MAFIC_VALIDATION=1; cargo run -p mafic-runtime --bin mafic-smoke` prints `validation: on, 0 issue(s)` on the RTX 4090 (2026-11-21). **M0/M1a closed; next is M2.**

### 3. M2 — Device dossier ✓ (680M; 4090 pending)

Run: `cargo run -p mafic-runtime --bin mafic-dossier` → `profiles/device/<name>-<deviceid>.json` plus a pass/fail check list. Done on the 680M ([profiles/device/amd-radeon-tm-graphics-1681.json](../profiles/device/amd-radeon-tm-graphics-1681.json)); **run it on the 4090 and commit that JSON too.**

680M findings worth remembering: subgroup 32..=64 (default 64), required size supported on COMPUTE; **maxMemoryAllocationSize = maxBufferSize = 2 GiB** (weight loader must split big tensors); **32 KiB shared memory**; dedicated transfer family exists; driver advertises 16×16×16 coopmat (fp16/int8 + bf16/fp8 types `ash` 0.38 doesn't name) on RDNA2, which has no WMMA hardware, so treat as likely emulated until benchmarked.

- [x] Add `mafic-dossier` bin: `PhysicalDeviceSummary` plus queue families (flag the **dedicated transfer** family), memory heaps/types (device-local + host-visible / ReBAR), `timestampPeriod`, subgroup props incl. `minSubgroupSize` / `maxSubgroupSize` / `requiredSubgroupSizeStages` and supported ops, and support for `shaderFloat16`, 16/8-bit storage, `shaderInt8`, `VK_KHR_cooperative_matrix`, `VK_KHR_shader_integer_dot_product`, `VK_EXT_memory_budget`.
- [x] Write JSON to `profiles/device/<device>.json` (committed; dossiers are product data).
- [x] Cross-check against [workstreams/subgroup-wave32.md](workstreams/subgroup-wave32.md) checklist.

**Files to touch:** `crates/runtime/src/device.rs`, new `src/bin/dossier.rs`. Add `serde` + `serde_json` to the workspace.

### 4. M2b — Wedge feasibility (~2 days) ← **next, on the 4090 box**

Not measurable on the 680M: an iGPU has no PCIe link or separate VRAM.

- [x] Pinned H2D/D2H bandwidth probe (256 MB copies on the transfer queue): `mafic-pcie`, numbers in [Resume here](#-resume-here-paused-2026-11-27); RESULTS row still to add.
- [ ] llama.cpp Vulkan on the 4090 with a model larger than the cap: best `-ngl` (and `-ot` for an MoE) at batch 1, batch 8–32, and prefill → RESULTS.
- [ ] Napkin model (see [memory-orchestration.md](workstreams/memory-orchestration.md#napkin-math-do-this-before-building-m11-per-m2b)) → **pick the M13 scenario** and record it in PLAN.

### 5. M3 — Subgroup-32 reduction + timers ✓ (680M; 4090 pending)

Run: `cargo run -p mafic-runtime --bin mafic-reduce -- [--n N] [--wg 64..1024] [--runs K]`; test: `cargo test -p mafic-runtime` (GPU test skips if no device).

- [x] Kernel shaders in GLSL: `build.rs` compiles every `shaders/*.comp` with `glslc` from `VULKAN_SDK` (or PATH), embeds SPIR-V + sha256 (`spv::shader(name).spv_hash`). `vector_add.wgsl` still goes through naga for the smoke.
- [x] Device creation requires `apiVersion >= 1.3` and enables `subgroupSizeControl`, `computeFullSubgroups`, `synchronization2`, **`maintenance4`** (glslc's vulkan1.3 target emits `LocalSizeId` for `local_size_x_id`; validation caught it).
- [x] `subgroup_reduce.comp` (`subgroupAdd`, workgroup size = spec constant 0); pipeline pins `requiredSubgroupSize = 32` + `REQUIRE_FULL_SUBGROUPS`. Shader reports `gl_SubgroupSize`; host asserts 32. On the 680M it reports **32** (driver default is 64).
- [x] GPU timestamps (`vkCmdWriteTimestamp2` around the dispatch, masked by `timestampValidBits`, scaled by `timestampPeriod`).
- [x] Exact CPU reference (integer-valued inputs, so no tolerance) in `tests/subgroup_reduce.rs`.
- [x] New `compute.rs`: RAII `HostBuffer`, `ComputeKernel` (spec constants + required subgroup size), `Submitter` (timed dispatch). Use these for M4 instead of hand-rolled Vulkan.

### 6. M4 + M4a — GEMM/GEMV + autotune (**critical path**)

M4 doesn't depend on M2b's answer (M2b picks the M13 scenario for Phase 3), so start it on the 680M and do M2b at the 4090 when convenient. Build on `compute.rs` (`HostBuffer`, `ComputeKernel`, `Submitter`); tiles go in spec constants; respect the 680M's 32 KiB shared memory and 2 GiB buffer cap. Bandwidth reference on the 680M: ~72 GB/s (RESULTS, M3 row).

- [x] `kernels` crate: FP16/FP32 tiled GEMM **and** a matrix-vector (M=1) kernel; tiles via specialization constants (4090, 2026-11-28; 680M re-run pending).
  - Weights are N×K row-major (GGUF layout); activations/outputs f32, f32 accumulation. f16 weights are unpacked in-shader with `unpackHalf2x16`, so no `shaderFloat16`/16-bit-storage features are needed.
  - GEMV: one 32-lane subgroup per `rows` rows, vec4 loads, `subgroupAdd`; needs K % 4 == 0. Spec constants: `wg_size`, `rows`.
  - GEMM: C = A·Bᵀ, BM×BN×BK shared tiles, TM×TN per thread, any M/N/K. Spec constants: BM, BN, BK, TM, TN (+ derived WG size).
  - Runtime additions: `DeviceBuffer` (device-local), `GpuBuffer` trait (`ComputeKernel::bind` takes `&[&dyn GpuBuffer]`), `Submitter::upload/download` (staged).
  - Test data are multiples of 1/256 (exact in f16), so f16 and f32 variants see identical numbers. Tolerance: 4·√K·ε·Σ|a·b|.
  - GEMV timing rotates ≥256 MiB of weight copies so numbers come from DRAM, not the 72 MiB L2.
  - Perf levers for M4a/M5: GEMM shared-store bank conflicts (K-major tiles, no padding), scalar loads, too few workgroups for small N (router/KV: split-K), small GEMVs latency-bound (fuse/batch in M6/M7). Open question: f32 lm_head GEMV only 466 GB/s vs 970 for f16.
- [x] `tune` crate gets a `[[bin]]`: `cargo run --release -p mafic-tune -- --kernel gemm --grid small` → `profiles/autotune/<device>.json` (4090, 2026-11-28).
- [ ] Loader in `runtime` picks profile by device fingerprint ([strategy/autotuning.md](strategy/autotuning.md)).

Do **not** start GGUF or paging until **M4b** (loader reads autotune DB) works.

### 7. Parallel (low priority until M4)

- [ ] Fill [ggml-vulkan-notes.md](ggml-vulkan-notes.md) while profiling stock llama.cpp Vulkan on 4090 (M2b runs count).
- [ ] One row in [profiling/RESULTS.md](../profiling/RESULTS.md) for M1 wall time (optional).

## Milestone map (reminder)

```text
DONE         → M1 smoke, M1a validation, M2 dossier, M3 subgroup reduce + timers (680M)
DONE         → M2b wedge feasibility (4090), M13 scenario locked
DONE         → M4 GEMM/GEMV (4090; 680M re-run pending)
DONE         → M4a tune CLI, M4b loader, M5 roofline, M6 ops, M6a, M7 executor, M8 GGUF + tokenizer (4090)
DONE         → M9–M13 (parity, VRAM budget, residency, overlap, wedge closed 2026-11-29)
DONE         → M14 serve (2026-12-03), M15 repro bundle (2026-12-03; Linux run owed)
YOU ARE HERE → M16 consumer cards day 1 (prep done; needs runs on a mid-range AMD card and an Intel Arc)
Critical     → M10–M12 residency → M13 VRAM wedge
```

Full checklist: [PLAN.md](PLAN.md#milestone-checklist)

## Known gaps / tech debt

- **Allocation:** raw `vkAllocateMemory` in smoke; introduce `gpu-allocator` at M4+ (final allocator decision at M10).
- **Timestamps:** M1 only has wall clock; timestamp queries land in **M3** (autotune at M4a depends on them).
- **Device setup:** one queue on the first compute family plus one on the first dedicated transfer family (`DeviceContext::transfer`, M2b). Requires Vulkan 1.3 features + `hostQueryReset`. M12 still needs timeline semaphores and queue-ownership transfers (the M2b probe uses CONCURRENT buffers).
- **Smoke resource cleanup:** `harness.rs` (M1 smoke) still hand-rolls Vulkan objects and leaks them on early-return errors. New code uses the RAII types in `compute.rs`; port the smoke when touched.
- **Buffers:** `DeviceBuffer` + staged `Submitter::upload/download` exist (M4). `subgroup_reduce` still uses `HostBuffer` (hence PCIe-bound on the 4090). `bandwidth.rs` keeps its own `RawBuffer`; fold it into `compute.rs` when touched. One allocation per buffer: fine until weights load (M8), then `gpu-allocator` or a sub-allocator.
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
| `MAFIC_VALIDATION` | `1` enables `VK_LAYER_KHRONOS_validation` + debug-utils messenger (needs the SDK) |
| `MAFIC_PREFER_VENDOR` | `amd`, `nvidia` or `intel` (or a hex vendor id) when several GPUs are installed; see [testing-amd.md](testing-amd.md) |
| `MAFIC_DEVICE_INDEX` | Force Vulkan physical device index |

## AMD / Radeon Pro testing

**Same smoke binary, same SPIR-V.** Formal milestone is **M16**, but run smoke on any AMD Vulkan GPU anytime:

```powershell
$env:MAFIC_PREFER_VENDOR = "amd"
cargo run -p mafic-runtime --bin mafic-smoke
```

Expect the smoke to print `subgroup_size: 64` on AMD (driver default); kernels pin 32 from M3. Full checklist: [testing-amd.md](testing-amd.md).

## One-line goal (unchanged)

Solo standalone runtime: **autotuned Vulkan LLM inference** with **PCIe residency wedge**. Dethrone CUDA by winning **under VRAM cap** and **on non-NVIDIA**, not on day-one H100 lore.

## When you sit down next

**At the mini PC (680M):**

1. Re-run M4 + M4a there: `cargo test --release -p mafic-kernels`, `mafic-matmul` (with `MAFIC_VALIDATION=1` once), then `mafic-tune -- --kernel all --grid small` and commit `profiles/autotune/amd-radeon-tm-graphics-1681.json`; add RESULTS rows. The f32 lm_head weights are 1.24 GB, under the 680M's 2 GiB buffer cap.

**At the 4090 desktop:**

1. ~~Dossier, validated reduce + tests, PCIe probe~~ ✓ (2026-11-27). ~~M2b~~ ✓, ~~M4~~ ✓ (2026-11-28).
2. ~~M4a~~ ✓. **M4b** profile loader (see [Resume here](#-resume-here-2026-11-28-after-m4a)). Owed: Vulkan llama.cpp re-run.

Note: `git fetch` over SSH failed from this box on 2026-11-27 (access rights), so push from somewhere that has the key.
