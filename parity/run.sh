#!/usr/bin/env bash
# M9 parity over the 3 fixed prompts for one model.
# Needs two llama-server instances of the same model: CUDA (-ngl 99) on $CUDA_PORT and
# CPU (-ngl 0) on $CPU_PORT. Output JSON goes to $OUT (default parity/out/<model>).
# PHASE=fetch only queries llama.cpp; PHASE=check only runs our side on saved JSON (for
# models where llama-server and our runtime cannot share VRAM). Default: both.
# Usage: [PHASE=fetch|check] parity/run.sh <model.gguf> <cuda_port> <cpu_port> [extra args, e.g. --cpu]
set -euo pipefail
model=$1 cuda=$2 cpu=$3; shift 3
here=$(cd "$(dirname "$0")" && pwd)
bin="$here/../target/release/vulkan-llm-parity"
out=${OUT:-$here/out/$(basename "$model" .gguf)}
mkdir -p "$out"
status=0
for i in 1 2 3; do
  case $i in
    1) pargs=(--prompt "The capital of France is") ;;
    2) pargs=(--chat --prompt "Write a Python function that checks whether a number is prime.") ;;
    3) pargs=(--prompt-file "$here/prompt3.txt") ;;
  esac
  echo "=== prompt $i ==="
  phase=${PHASE:-all}
  if [ "$phase" != check ]; then
    ids=$("$bin" -m "$model" "${pargs[@]}" --emit-ids)
    curl -s "localhost:$cuda/completion" \
      -d "{\"prompt\":$ids,\"n_predict\":64,\"temperature\":0,\"n_probs\":10,\"cache_prompt\":false}" > "$out/p$i.cuda.json"
    "$bin" -m "$model" "${pargs[@]}" --tf-prompts "$out/p$i.cuda.json" | "$here/llama_tf.sh" "$cpu" > "$out/p$i.cpu_tf.json"
  fi
  [ "$phase" = fetch ] && continue
  "$bin" -m "$model" "${pargs[@]}" --llama "$out/p$i.cuda.json" --floor "$out/p$i.cpu_tf.json" "$@" || status=1
done
exit $status
