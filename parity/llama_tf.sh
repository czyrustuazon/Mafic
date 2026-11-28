#!/usr/bin/env bash
# Teacher-forced llama.cpp query: for each prompt line on stdin (JSON token-id array),
# ask llama-server for 1 token with top-10 logprobs; emit one combined JSON
# {"completion_probabilities":[...]} on stdout.
# Usage: vulkan-llm-parity ... --tf-prompts cuda.json | parity/llama_tf.sh <port> > out.json
port=${1:?port}
printf '{"completion_probabilities":['
first=1
while read -r ids; do
  r=$(curl -s "localhost:$port/completion" -d "{\"prompt\":$ids,\"n_predict\":1,\"temperature\":0,\"n_probs\":10,\"cache_prompt\":true}")
  e=$(printf '%s' "$r" | perl -ne 'print $1 if /"completion_probabilities":\[(.*)\]\}\s*$/s')
  [ -n "$e" ] || { echo "bad response: $r" >&2; exit 1; }
  [ $first = 1 ] || printf ','
  first=0
  printf '%s' "$e"
done
printf ']}\n'
