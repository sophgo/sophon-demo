#!/usr/bin/env bash
#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

set -euo pipefail

dest=$(realpath -m "${1:?provide the data directory}")
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$dest/weights" "$dest/datasets"
code_rev=80ecbdddb9526727c312f2c837d97e0ddf04e01f
weights_rev=6b44a45873b4bbc7dca383922504430dc60eca23

fetch() {
  local url=$1 target=$2 expected=$3
  if [[ -f "$target" ]] && echo "$expected  $target" | sha256sum --status -c; then
    return
  fi
  curl --fail --location --retry 3 --continue-at - --output "$target.part" "$url"
  echo "$expected  $target.part" | sha256sum -c
  mv -- "$target.part" "$target"
}

fetch "https://codeload.github.com/Tencent/WeVisOne-VL/tar.gz/$code_rev" \
  "$dest/upstream.tar.gz" 6b1b0280c4fdd01feed432ed51b34c8c11e79f5b1346c5d13af1fbb01c040720
tar -xzf "$dest/upstream.tar.gz" -C "$dest"
while read -r digest filename; do
  url="https://huggingface.co/tencent/WeVisOne-VL-4B/resolve/$weights_rev/$filename"
  if [[ $filename == model.safetensors && -n ${WEVIS_MODEL_URL:-} ]]; then
    url=$WEVIS_MODEL_URL
  fi
  fetch "$url" "$dest/weights/$filename" "$digest"
done < "$here/weights.sha256"
python3 "$here/prepare_image.py" "$dest/WeVisOne-VL-$code_rev/demo/examples/images/parasol.jpg" \
  "$dest/datasets/parasol.png"
