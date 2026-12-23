#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dir=${MODEL_DIR:-"$HOME/models/muse-glimmer-1.5-30b"}
mkdir -p "$dir"
sums=$PWD/SHA256SUMS
cd "$dir"
while read -r hash file; do
  if [[ ! -f $file ]]; then
    curl -fL --retry 5 -C - -o "$file.part" "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/$file"
    echo "$hash  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
  else
    echo "$hash  $file" | sha256sum -c -
  fi
done < "$sums"
