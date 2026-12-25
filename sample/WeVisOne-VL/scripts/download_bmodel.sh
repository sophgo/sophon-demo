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

usage() {
  echo "Usage: $0 <cv84x6_4b|bm1684x_4b|bm1688_4b|bm1688_2b|cv186x_2b|all>" >&2
  exit 2
}

[[ $# -eq 1 ]] || usage
case "$1" in
  cv84x6_4b|bm1684x_4b|bm1688_4b|bm1688_2b|cv186x_2b|all) ;;
  *) usage ;;
esac
target=$1

sample=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$sample/.cache" "$sample/datasets"
stage=$(mktemp -d "$sample/.cache/download.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
base='open@sophgo.com:/sophon-demo/WeVisOne-VL'
legacy_base='open@sophgo.com:/sophon-demo/WeVisOne-VL-4B'

# DFSS writes the remote basename to the current directory. Verify it before
# installing it, including when the downloader reports success on a short read.
# Files only published in the old WeVisOne-VL-4B directory fall back to it.
fetch() {
  local name=$1 digest=$2 target_path=$3
  if [[ -f "$target_path" ]] && echo "$digest  $target_path" | sha256sum --status -c; then
    return
  fi
  mkdir -p "$(dirname "$target_path")"
  (
    cd "$stage"
    for url_base in "$base" "$legacy_base"; do
      rm -f -- "$name"
      if python3 -m dfss --url="$url_base/$name" >/dev/null 2>&1 &&
         echo "$digest  $name" | sha256sum --status -c; then
        mv -- "$name" "$target_path"
        exit 0
      fi
    done
    echo "failed to download or verify $name from DFSS" >&2
    exit 1
  )
}

manifest="$sample/scripts/bmodels.sha256"
case "$target" in
  cv84x6_4b)  pattern='  models/CV84X6/' ;;
  bm1684x_4b) pattern='  models/BM1684X/' ;;
  bm1688_4b)  pattern='  models/BM1688/(weights_w4bf16_seq256_bm1688_|wevisone_vl_4b_mask_f16_bm1688\.bmodel)' ;;
  bm1688_2b)  pattern='  models/BM1688/(weights_2b_w4bf16_seq256_bm1688_|wevisone_vl_2b_mask_f16_bm1688\.bmodel)' ;;
  cv186x_2b)  pattern='  models/CV186X/' ;;
  all)        pattern='  models/' ;;
esac
grep -E "$pattern" "$manifest" | while read -r digest path; do
  fetch "${path##*/}" "$digest" "$sample/$path"
done

# Common support package: 4B config, wevisone_vl prompts/code and test image.
support=wevisone-vl-4b-cv84x6-support-v0.1.1.tar.gz
support_sha=c53286de4deb0f67fac917b2c5bd5529bbfe3db0d87afb27390dde6d27adaae1
fetch "$support" "$support_sha" "$sample/.cache/$support"
tar -xzf "$sample/.cache/$support" -C "$stage"
upstream="$stage/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f"
mkdir -p "$sample/python"
[[ -d "$sample/python/config" ]] || cp -R "$stage/compiled/backbone/config" "$sample/python/"
[[ -d "$sample/python/wevisone_vl" ]] || cp -R "$upstream/wevisone_vl" "$sample/python/"
[[ -f "$sample/python/wevisone_vl/LICENSE" ]] || cp "$upstream/LICENSE" "$sample/python/wevisone_vl/LICENSE"
[[ -f "$sample/datasets/parasol.png" ]] || cp "$stage/datasets/parasol.png" "$sample/datasets/"

# 2B config (hidden_size=2048, plus embedding.bin for --embedding_disk bmodels).
if [[ "$target" == "bm1688_2b" || "$target" == "cv186x_2b" || "$target" == "all" ]]; then
  config_2b=config_2b.zip
  config_2b_sha=dea5c708a920b156d5b298e76aaece522751b0f14b4b3cf0c418824089cacbb8
  fetch "$config_2b" "$config_2b_sha" "$sample/.cache/$config_2b"
  if [[ ! -f "$sample/python/config_2b/config.json" || ! -f "$sample/python/config_2b/embedding.bin" ]]; then
    rm -rf -- "$sample/python/config_2b"
    python3 -m zipfile -e "$sample/.cache/$config_2b" "$sample/python/"
  fi
fi
