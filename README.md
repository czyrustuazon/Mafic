# Mafic

[![CI](https://github.com/czyrustuazon/Mafic/actions/workflows/ci.yml/badge.svg)](https://github.com/czyrustuazon/Mafic/actions/workflows/ci.yml)

**A Vulkan LLM runtime: run large language models on any modern GPU, not just NVIDIA's.**

## Why

Running AI models locally has quietly become an NVIDIA-only club. Most of the software is
built on CUDA, which only works on NVIDIA cards, so "buy an NVIDIA GPU" has become the default
advice for anyone who wants to run an LLM. That keeps prices high and leaves the people who own
AMD or Intel GPUs with slower, harder-to-install, or missing options.

Mafic is an attempt to break that lock-in. It uses **Vulkan**, an open graphics and
compute standard that every major GPU vendor already supports, so one program runs on NVIDIA,
AMD and Intel hardware with no CUDA install. The goals:

- **Your GPU, whatever brand.** The same download works on affordable modern AMD, Intel and
  NVIDIA cards.
- **Competitive speed.** Close to, and in some cases faster than, the CUDA-based tools.
- **Bigger models on smaller cards.** Run models that don't fully fit in your GPU's memory,
  without the usual collapse in speed.
- **Easy to use.** One program, a standard model file in, an OpenAI-compatible API out, so
  existing chat apps and tools can connect to it.
- **Numbers anyone can check.** Every benchmark claim comes with a one-command script to
  reproduce it.

More on the reasoning: [VISION.md](VISION.md).

## Where it stands

Early, but working, and correct on two vendors.

- **NVIDIA RTX 4090 (tuned).** Correct output on Qwen3-8B and Qwen3-Coder-30B-A3B (checked
  token by token against llama.cpp). With the 30B model held to 16 GB of VRAM, it beats the
  best-fitting llama.cpp CUDA configuration at the same memory use in every batch size
  measured: prefill 1.7–15× and decode 1.2–5.3× faster
  ([details](profiling/m13-sweep/README.md)).
- **AMD Radeon 680M (correct, not yet fast).** The same code and shaders pass every bring-up
  check on AMD's RDNA2 integrated GPU, including all 6 parity runs against llama.cpp. Speed is
  not competitive there yet: on this chip llama.cpp's Vulkan backend is about even at
  single-stream decode (16.1 vs 15.0 tokens/s) but 1.5–3× faster at prefill and 3–4.3× at
  batched decode, because it uses int8 dot products on
  GPUs without matrix cores and Mafic does not yet. That path is on the
  [roadmap](docs/PLAN.md).
- **Next: discrete AMD Radeon and Intel Arc cards.** Correctness carries over; speed needs
  each card's own tuning run and the hardware to measure on. If you can test on one, see
  [docs/testing-amd.md](docs/testing-amd.md).

Today it supports:

- **Models:** Qwen3 (e.g. Qwen3-8B) and Qwen3 mixture-of-experts (e.g. Qwen3-Coder-30B-A3B), as
  `Q4_K_M` GGUF files. More model families come later.
- **GPUs:** tested on NVIDIA RTX 4090 and AMD Radeon 680M. Other cards with a Vulkan 1.3 driver
  and 32-wide subgroups may work but are untested. Older AMD cards that only run 64-wide
  (GCN: RX 400/500 series, Vega) are out of scope.
- **Systems:** Windows 11 (main), Linux (builds in CI; less tested on hardware).

## Setup

There are no prebuilt downloads yet, so you build it from source.

### 1. Install the prerequisites

- **An up-to-date GPU driver** with Vulkan 1.3 support (any recent NVIDIA, AMD or Intel driver).
- **Rust** 1.77 or newer: install from [rustup.rs](https://rustup.rs).
- **The Vulkan SDK** from [LunarG](https://vulkan.lunarg.com/sdk/home). The build needs its
  `glslc` shader compiler. The installer sets `VULKAN_SDK` for you; on Linux your distro's
  `glslc` / `shaderc` package also works.

### 2. Build

```sh
git clone https://github.com/czyrustuazon/Mafic.git
cd Mafic
cargo build --release --workspace
```

Check that your GPU is detected:

```sh
target/release/mafic-smoke
```

It should print `samples_ok: true`.

### 3. Get a model

Download a supported GGUF file, for example
[Qwen3-8B-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf)
(5 GB, needs an 8 GB GPU) into a `models` folder.

### 4. Run it

Chat from the command line (on Windows, use `target\release\...`):

```sh
target/release/mafic-run --model models/Qwen3-8B-Q4_K_M.gguf --chat --prompt "Explain Vulkan in one paragraph."
```

Or start a server that OpenAI-compatible apps can use:

```sh
target/release/mafic-serve --model models/Qwen3-8B-Q4_K_M.gguf --port 8080
```

Then point your app at `http://localhost:8080/v1`, or test it:

```sh
curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

If the model is too big for your GPU, add `--vram-budget 12G` (or whatever your card has) and
it keeps the rest in system memory.

**More than one GPU?** Pick one with `MAFIC_PREFER_VENDOR=amd` (or `nvidia`, `intel`).

## Check the numbers yourself

One command builds, tests, checks correctness and benchmarks on your machine:

```sh
repro/run.sh  --models ./models    # Linux
.\repro\run.ps1 --models .\models    # Windows
```

See [repro/README.md](repro/README.md). Testing on a new AMD or Intel card is especially
welcome: see [docs/testing-amd.md](docs/testing-amd.md).

## Known issues

- **Slow on GPUs without matrix cores** (e.g. AMD RDNA2, older Intel): batched decode and
  prefill fall back to f32 math. An int8 dot-product path is planned.
- **Intermittent test crash on the Radeon 680M:** the `ops` test binary sometimes exits with
  `STATUS_STACK_BUFFER_OVERRUN` when tests run in parallel. It never happens with
  `cargo test -- --test-threads=1`, and model runs are not affected. The cause is not yet found.
- **Integrated GPUs and long prompts:** a very long prefill on a slow iGPU can approach the
  Windows GPU timeout. Mafic splits work per layer to avoid it, and if the GPU does hang it
  exits with an error after `MAFIC_GPU_TIMEOUT` seconds (default 120) instead of waiting
  forever.
- **Only Qwen3 models in `Q4_K_M`** are supported so far.

## Learn more

- [How it works (technical overview)](docs/TECHNICAL.md)
- [Vision](VISION.md)
- [Roadmap](docs/PLAN.md)
- [Development log](docs/devlog.md)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Unless you explicitly state otherwise, any
contribution you intentionally submit for inclusion in this work, as defined in the Apache-2.0
license, shall be dual-licensed as above, without any additional terms or conditions.
