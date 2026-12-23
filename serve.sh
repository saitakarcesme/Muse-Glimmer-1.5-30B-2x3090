#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
dir=${MODEL_DIR:-"$HOME/models/muse-glimmer-1.5-30b"}
server=${LLAMA_SERVER:-"$PWD/llama.cpp/build/bin/llama-server"}
args=()
if [[ ${DFLASH:-1} == 1 ]]; then
  args+=(--spec-type draft-dflash2 --spec-draft-n-max "${DRAFT_MAX:-15}" -md "$dir/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
fi
launch() {
  CUDA_VISIBLE_DEVICES="$1" "$server" -m "$dir/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
    -ngl 99 -np 1 -c "$2" -ctk f16 -ctv f16 -fa on --alias muse --host 127.0.0.1 --port "$3" --jinja "${args[@]}" &
  pids+=("$!")
}
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
launch "${GPU0:-0}" "${CTX0:-65536}" 18171
launch "${GPU1:-1}" "${CTX1:-262144}" 18172
wait -n
