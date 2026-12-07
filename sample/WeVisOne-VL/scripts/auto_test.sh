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
sample=$(cd "$(dirname "$0")/.." && pwd)
mode=soc_test
target=BM1684X2
device=0
while getopts ":m:t:s:d:" option; do
  case "$option" in
    m) mode=$OPTARG ;;
    t) target=$OPTARG ;;
    s) export LIBSOPHON_ROOT=$OPTARG ;;
    d) device=$OPTARG ;;
    *) echo "Usage: $0 -m compile_mlir|soc_build|soc_test -t BM1684X2 [-s SDK] [-d TPU]" >&2; exit 2 ;;
  esac
done
if [[ ${target^^} != BM1684X2 && ${target^^} != CV84X6 ]]; then
  echo "This sample targets CV84X6 / BM1684X2" >&2
  exit 2
fi
work=$(realpath "${WEVIS_WORK:-$sample}")
cd "$work"
case "$mode" in
  compile_mlir)
    python3 "$sample/scripts/compile_backbone.py" weights compiled/backbone
    bash "$sample/scripts/gen_decoder.sh" weights compiled/mask
    sha256sum compiled/backbone/*.bmodel compiled/mask/mask.bmodel > compiled/SHA256SUMS
    exit 0 ;;
  soc_build)
    exec bash "$sample/scripts/build_runtime.sh" ;;
  soc_test) ;;
  *) echo "Unsupported mode: $mode" >&2; exit 2 ;;
esac
model_args=()
if [[ ! -d "$work/models/CV84X6" && -d "$work/compiled/backbone" ]]; then
  # Locally compiled backbones carry a build timestamp.
  shopt -s nullglob
  candidates=(compiled/backbone/*.bmodel)
  if [[ -z ${WEVIS_BACKBONE:-} && ${#candidates[@]} != 1 ]]; then
    echo "Set WEVIS_BACKBONE to the compiled backbone to test" >&2
    exit 2
  fi
  model_args+=(--backbone "${WEVIS_BACKBONE:-${candidates[0]}}" --decoder compiled/mask/mask.bmodel
               --config compiled/backbone/config)
elif [[ -n ${WEVIS_BACKBONE:-} ]]; then
  model_args+=(--backbone "$WEVIS_BACKBONE")
fi
image=datasets/parasol.png
output=board-results
for task in referring matting; do
  python3 "$sample/python/inference.py" "${model_args[@]}" \
    --image "$image" --task "$task" --query "the red umbrella in the lower center" \
    --device "$device" --warmup 1 --repeat 3 --output "$output/$task"
done
