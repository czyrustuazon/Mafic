#!/usr/bin/env bash
# M15 repro (Linux / macOS / Git Bash): build, run the tests, then check correctness and
# throughput against the expected bands in repro/manifest.json.
# Usage: repro/run.sh --models <dir with the GGUFs> [--suite 8b|30b-16g] [--runs N]
#        [--skip-tests] [any other vulkan-llm-repro option]
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

skip_tests=0
args=()
for a in "$@"; do
  if [ "$a" = --skip-tests ]; then skip_tests=1; else args+=("$a"); fi
done

if ! command -v glslc >/dev/null 2>&1 && [ ! -x "${VULKAN_SDK:-/nonexistent}/bin/glslc" ]; then
  echo "glslc not found: install the LunarG Vulkan SDK (or your distro's shaderc/glslc) and set VULKAN_SDK" >&2
  exit 2
fi

cargo build --release --workspace
if [ "$skip_tests" = 0 ]; then
  cargo test --release --workspace
fi
exec target/release/vulkan-llm-repro ${args[@]+"${args[@]}"}
