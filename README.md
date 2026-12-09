# Mafic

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

Early, but working. On an RTX 4090 it runs Qwen3 models with correct output (checked against
llama.cpp), and with the 30B model squeezed into 16 GB it beats llama.cpp on CUDA at the same
memory use. Testing on AMD and Intel consumer cards is the current focus.

Today it supports:

- **Models:** Qwen3 (e.g. Qwen3-8B) and Qwen3 mixture-of-experts (e.g. Qwen3-Coder-30B-A3B), as
  `Q4_K_M` GGUF files. More model families come later.
- **GPUs:** tested on NVIDIA RTX 4090; AMD and Intel are in bring-up. Other cards with a
  Vulkan 1.3 driver may work but are untested.
- **Systems:** Windows 11 (main), Linux (builds; less tested).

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

## Learn more

- [How it works (technical overview)](docs/TECHNICAL.md)
- [Vision](VISION.md)
- [Roadmap](docs/PLAN.md)
