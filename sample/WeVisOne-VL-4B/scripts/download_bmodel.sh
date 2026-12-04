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
work=$(realpath -m "${1:?provide the destination directory}")
mkdir -p "$work/compiled/backbone" "$work/compiled/mask"
stage=$(mktemp -d "$work/.wevis-download.XXXXXXXX")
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

backbone=weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel
fetch "$backbone" 2de1f8441953c0b772862f1a3adeefef1a7cd289b8a39cd8e7f8a77318c9e26f \
  "$work/compiled/backbone/$backbone"
fetch wevisone_vl_4b_mask_f16_bm1684x2.bmodel 6194b6a1cbe59450eea93cd099048a705fd1486cc72817a8753087c71a120a94 \
  "$work/compiled/mask/mask.bmodel"
fetch wevisone-vl-4b-cv84x6-support-v0.1.1.tar.gz c53286de4deb0f67fac917b2c5bd5529bbfe3db0d87afb27390dde6d27adaae1 \
  "$work/wevisone-vl-4b-cv84x6-support-v0.1.1.tar.gz"
cd "$work"
tar -xzf wevisone-vl-4b-cv84x6-support-v0.1.1.tar.gz
sha256sum -c compiled/SHA256SUMS
