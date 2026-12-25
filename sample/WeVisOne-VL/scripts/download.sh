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
target=${2:-4b}
case "$target" in
  4b|2b) ;;
  *) echo "Usage: $0 <dest_dir> [4b|2b]" >&2; exit 2 ;;
esac

here=$(cd "$(dirname "$0")" && pwd)
code_rev=80ecbdddb9526727c312f2c837d97e0ddf04e01f
if [[ "$target" == "4b" ]]; then
  weights_rev=6b44a45873b4bbc7dca383922504430dc60eca23
  repo=tencent/WeVisOne-VL-4B
  weights_dir="$dest/weights"
  manifest="$here/weights.sha256"
else
  weights_rev=fcf8c8ca7fa481b514005ef591c8b72bed39618a
  repo=tencent/WeVisOne-VL-2B
  weights_dir="$dest/weights_2b"
  manifest="$here/weights_2b.sha256"
fi
mkdir -p "$weights_dir" "$dest/datasets"

fetch() {
  local url=$1 target_path=$2 expected=$3
  if [[ -f "$target_path" ]] && echo "$expected  $target_path" | sha256sum --status -c; then
    return
  fi
  curl --fail --location --retry 3 --continue-at - --output "$target_path.part" "$url"
  echo "$expected  $target_path.part" | sha256sum -c
  mv -- "$target_path.part" "$target_path"
}

upstream="$dest/WeVisOne-VL-$code_rev"
if [[ ! -d "$upstream" ]]; then
  fetch "https://codeload.github.com/Tencent/WeVisOne-VL/tar.gz/$code_rev" \
    "$dest/upstream.tar.gz" 6b1b0280c4fdd01feed432ed51b34c8c11e79f5b1346c5d13af1fbb01c040720
  tar -xzf "$dest/upstream.tar.gz" -C "$dest"
fi
while read -r digest filename; do
  url="https://huggingface.co/$repo/resolve/$weights_rev/$filename"
  if [[ $filename == model.safetensors && -n ${WEVIS_MODEL_URL:-} ]]; then
    url=$WEVIS_MODEL_URL
  fi
  fetch "$url" "$weights_dir/$filename" "$digest"
done < "$manifest"
if [[ ! -f "$dest/datasets/parasol.png" ]]; then
  python3 "$here/prepare_image.py" "$upstream/demo/examples/images/parasol.jpg" \
    "$dest/datasets/parasol.png"
fi
