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
if [[ $# -ne 1 || $1 != cv84x6_4b ]]; then
  echo "Usage: $0 cv84x6_4b" >&2
  exit 2
fi
sample=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$sample/models/CV84X6" "$sample/.cache" "$sample/datasets"
stage=$(mktemp -d "$sample/.cache/download.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
base='open@sophgo.com:/sophon-demo/WeVisOne-VL-4B'

# DFSS writes the remote basename to the current directory. Verify it before
# installing it, including when the downloader reports success on a short read.
fetch() {
  local name=$1 digest=$2 target=$3
  if [[ -f "$target" ]] && echo "$digest  $target" | sha256sum --status -c; then
    return
  fi
  (
    cd "$stage"
    python3 -m dfss --url="$base/$name"
    echo "$digest  $name" | sha256sum -c -
    mv -- "$name" "$target"
  )
}

while read -r digest path; do
  fetch "${path##*/}" "$digest" "$sample/$path"
done < "$sample/scripts/bmodels.sha256"

support=wevisone-vl-4b-cv84x6-support-v0.1.1.tar.gz
fetch "$support" c53286de4deb0f67fac917b2c5bd5529bbfe3db0d87afb27390dde6d27adaae1 "$sample/.cache/$support"
tar -xzf "$sample/.cache/$support" -C "$stage"
upstream="$stage/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f"
cp -R "$stage/compiled/backbone/config" "$upstream/wevisone_vl" "$sample/python/"
cp "$upstream/LICENSE" "$sample/python/wevisone_vl/LICENSE"
cp "$stage/datasets/parasol.png" "$sample/datasets/"
