# Reproducing the numbers (M15)

One command builds the runtime, runs the test suite, checks that batched generation is
correct, and measures throughput against the bands we measured. It runs on Windows and Linux.

## What you need

- A GPU with a **Vulkan 1.3** driver. The `30b-16g` suite (the headline) needs **more than
  16 GiB of free VRAM** (a 24 GB card), since it holds itself to a 16 GiB budget. It also
  needs about 4 GiB of free RAM for the experts kept in host memory. The `8b` suite runs on
  any card with 8 GB.
- **Rust** 1.77 or newer (`rustup`).
- **glslc**, from the [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home). Set
  `VULKAN_SDK`, or put `glslc` on `PATH` (on Linux, the distro's `glslc`/`shaderc` package
  also works).
- The models. The URLs are pinned to a Hugging Face revision, and the tool checks every
  file's size and SHA-256:

  | Key | File | Size | SHA-256 |
  |---|---|---|---|
  | `qwen3-8b` | [Qwen3-8B-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf) | 5.03 GB | `d98cdcbd…5745785` |
  | `qwen3-coder-30b-a3b` | [Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf) | 18.56 GB | `fadc3e5f…056f088ad` |

  ```sh
  mkdir -p models && cd models
  curl -LO https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf
  curl -LO https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
  ```

  The full hashes are in [manifest.json](manifest.json).

Close other GPU programs before measuring (check with `nvidia-smi` or your vendor's tool).
Anything else holding VRAM or compute changes the numbers.

## Run

```sh
repro/run.sh  --models ./models          # Linux / macOS / Git Bash
repro\run.ps1 --models .\models          # Windows PowerShell
```

The tool searches `--models` up to four directories deep. Useful options:

- `--suite 8b` or `--suite 30b-16g`: run one suite only (the default is both).
- `--runs N`: number of benchmark runs; rows report the median (default 3).
- `--skip-tests`: skip `cargo test`.
- `--model KEY=PATH`: point at one file directly.
- `--list`: print the models, suites and reference bands.

On a 4090, after the build and tests, the `8b` suite takes about 1.5 minutes and `30b-16g`
about 4.5 minutes. Each run loads the model again, and the 30B verify is included.

## What it does

For each suite it runs `vulkan-llm-batched`, our equivalent of llama.cpp's
`llama-batched-bench`. B sequences each get a 128-token prompt (prefilled together), then
128 decode steps run over all B at once.

1. **Model check.** The file's size and SHA-256 must match the manifest. Hashes are cached in
   `target/repro-hash-cache.json`.
2. **Correctness.** `--verify`: each sequence's greedy tokens in the batch must match running
   that sequence alone. Below 24 rows the batch uses the same kernels as a single sequence, so
   the tokens must be identical.
3. **Throughput.** `--runs` fresh processes. Per batch size it reports prefill (PP) and decode
   (TG) tokens/s, the median over the runs.
4. **Verdict.** If the manifest has a band for your GPU (keyed by the same device slug that
   names `profiles/autotune/<slug>.json`), each row passes at ≥ (1 − tolerance) × expected.
   The 4090 tolerance is 15%. Rows more than 15% above are flagged `high` and still pass. Without a band, the numbers are reported
   and marked `unrated`.

It prints a table per suite and writes a JSON report to `repro/out/`. It exits with 1 if
anything fails, and with 2 on a usage or setup error.

## Expected bands

Measured on an RTX 4090 (driver 610.60, fingerprint `10de:2684:988f0000`), i9-14900KF, PCIe
4.0 x16, Windows 11. Median of 3 runs, tokens/s.

| Suite | B | Prefill (PP) | Decode (TG) |
|---|---|---|---|
| `8b` (full VRAM, 6.3 GiB peak) | 1 | 3866 | 122 |
| | 8 | 4821 | 467 |
| | 16 | 4924 | 848 |
| | 32 | 4891 | 1575 |
| `30b-16g` (16 GiB budget, 15.83 GiB peak, 28 of 128 experts per layer in host memory) | 1 | 2145 | 138 |
| | 8 | 5388 | 361 |
| | 16 | 8475 | 541 |
| | 32 | 8480 | 823 |
| | 64 | 8450 | 1238 |

Re-recorded on 2026-12-04 after batched decode moved to the split-K tensor-core GEMM. The
first bands (2026-12-03) had decode at 225 / 239 / 1104 (8b, B=8/16/32) and 292 / 343 / 755 /
1172 (30b-16g, B=8–64).

**Variance.** Within one session the three runs agree to within about 2%. Between sessions
on the same machine the 30B suite drifted more: two sessions on 2026-12-03 measured
0.88–0.95× of that day's band in every row, and the 8B suite 0.98–0.99×. The 15% tolerance
covers this drift. If you are near the bottom of the band, close background GPU users and
re-run.

From 4 rows, the dense projections and the LM head run on the tensor-core GEMM, which splits
K across workgroups when the rows are few. From 16 rows, the MoE experts run on it too.
Below that, decode uses per-row GEMVs.

The `30b-16g` rows are the M13 result: the model is 17.3 GiB of weights, and the experts that
don't fit the 16 GiB budget stay in pinned host memory. See
[profiling/m13-sweep/README.md](../profiling/m13-sweep/README.md) for the llama.cpp CUDA
comparison at the same peak VRAM.

## If your numbers differ

- **Different driver.** Autotune profiles are keyed by vendor, device *and* driver version.
  Rows measured on another driver are dropped as stale, and the kernels fall back to defaults.
  The tool warns when no rows are usable. Re-tune, which takes a few minutes and writes
  `profiles/autotune/<slug>.json`:

  ```sh
  target/release/vulkan-llm-tune --kernel all --grid small
  target/release/vulkan-llm-tune --kernel gemv_q --grid full
  ```

- **New GPU, first time.** `--bringup` runs the full device bring-up before the suites:
  smoke, dossier, autotune, a validation-layer pass, and parity against llama.cpp. It
  records a band if the device has none. See
  [docs/testing-amd.md](../docs/testing-amd.md#day-1-one-command-m16).
- **Different GPU.** There's no band yet. The numbers are still printed and the correctness
  check still applies. To record a band for your device:
  `vulkan-llm-repro --models DIR --record --host "<CPU, PCIe link, OS>"`. This writes the
  medians into `manifest.json`.
- **30b-16g slower, especially decode at B=1–16.** The cold experts are read over PCIe, so a
  slower link (PCIe 3.0, x8) or a busy host lowers those rows.
- **Batched verify at B ≥ 24** goes through the tensor-core GEMM (f16 inputs), where near-tie
  token flips are allowed. The suites verify at B ≤ 8 only.
