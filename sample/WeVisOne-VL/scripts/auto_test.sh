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
target=CV84X6
model=auto
device=0
while getopts ":m:t:s:d:n:a:" option; do
  case "$option" in
    m) mode=$OPTARG ;;
    t) target=$OPTARG ;;
    s) export LIBSOPHON_ROOT=$OPTARG ;;
    d) device=$OPTARG ;;
    n) model=$OPTARG ;;
    a) : ;;  # SAIL path, accepted for auto_test_regression.sh compatibility (unused)
    *) echo "Usage: $0 -m compile_mlir|soc_build|soc_test|pcie_test -t CV84X6|BM1684X|BM1688|CV186X [-n 4b|2b] [-s SDK] [-d TPU]" >&2; exit 2 ;;
  esac
done
case "${target^^}" in
  BM1684X2|CV84X6) chip=CV84X6 ;;
  BM1684X) chip=BM1684X ;;
  BM1688) chip=BM1688 ;;
  CV186X|CV186AH) chip=CV186X ;;
  *) echo "Unsupported target: $target (CV84X6|BM1684X|BM1688|CV186X)" >&2; exit 2 ;;
esac
if [[ "$model" == "auto" ]]; then
  if [[ "$chip" == "CV186X" ]]; then model=2b; else model=4b; fi
fi
case "$model" in
  4b|2b) ;;
  *) echo "Unsupported model: $model (4b|2b)" >&2; exit 2 ;;
esac
if [[ "$chip" == "CV186X" && "$model" == "4b" ]]; then
  echo "CV186X (SE9-8, 4 GB DDR) cannot run the 4B backbone; use 2B." >&2
  exit 2
fi
if [[ ( "$chip" == "CV84X6" || "$chip" == "BM1684X" ) && "$model" == "2b" ]]; then
  echo "No published 2b model for $chip (available: CV84X6/BM1684X/BM1688 4B, BM1688/CV186X 2B)." >&2
  exit 2
fi
chip_lc=$(echo "$chip" | tr 'A-Z' 'a-z')

work=$(realpath "${WEVIS_WORK:-$sample}")
cd "$work"
case "$mode" in
  compile_mlir)
    weights=${WEVIS_WEIGHTS_DIR:-weights}
    bb_args=("$weights" compiled/backbone --chip "$chip_lc")
    if [[ "$model" == "2b" ]]; then
      bb_args+=(--q-group-size 32)
    fi
    if [[ "$chip" == "CV186X" ]]; then
      bb_args+=(--embedding-disk)
    fi
    python3 "$sample/scripts/compile_backbone.py" "${bb_args[@]}"
    bash "$sample/scripts/gen_decoder.sh" "$weights" compiled/mask "$chip_lc"
    sha256sum compiled/backbone/*.bmodel compiled/mask/mask.bmodel > compiled/SHA256SUMS
    exit 0 ;;
  soc_build)
    exec bash "$sample/scripts/build_runtime.sh" ;;
  soc_test|pcie_test)
    if [[ "$mode" == "pcie_test" ]]; then
      echo "pcie_test uses the same BMRT Python flow as soc_test (no separate PCIe build)." >&2
    fi
    ;;
  *) echo "Unsupported mode: $mode" >&2; exit 2 ;;
esac

# Expected model files for the selected chip/model.
case "$chip:$model" in
  CV84X6:4b)
    backbone="models/CV84X6/weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel"
    decoder="models/CV84X6/wevisone_vl_4b_mask_f16_bm1684x2.bmodel"
    config=python/config ;;
  BM1684X:4b)
    backbone="models/BM1684X/weights_w4bf16_seq256_bm1684x_1dev_static_20261217_154813.bmodel"
    decoder="models/BM1684X/wevisone_vl_4b_mask_bf16_bm1684x.bmodel"
    config=python/config ;;
  BM1688:4b)
    backbone="models/BM1688/weights_w4bf16_seq256_bm1688_2core_static_20261217_155605.bmodel"
    decoder="models/BM1688/wevisone_vl_4b_mask_f16_bm1688.bmodel"
    config=python/config ;;
  BM1688:2b)
    backbone="models/BM1688/weights_2b_w4bf16_seq256_bm1688_2core_static_20261217_202646.bmodel"
    decoder="models/BM1688/wevisone_vl_2b_mask_f16_bm1688.bmodel"
    config=python/config_2b ;;
  CV186X:2b)
    backbone="models/CV186X/weights_2b_w4bf16_seq256_cv186x_1core_static_20261217_204648.bmodel"
    decoder="models/CV186X/wevisone_vl_2b_mask_f16_cv186x.bmodel"
    config=python/config_2b ;;
  *)
    echo "No published $model model for $chip (available: CV84X6/BM1684X/BM1688 4B, BM1688/CV186X 2B)." >&2
    exit 2 ;;
esac

model_args=()
if [[ ! -d "$work/models/$chip" && -d "$work/compiled/backbone" ]]; then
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
  [[ -f "$work/$decoder" ]] && model_args+=(--decoder "$work/$decoder")
  [[ -d "$work/$config" ]] && model_args+=(--config "$work/$config")
else
  for f in "$backbone" "$decoder"; do
    if [[ ! -f "$work/$f" ]]; then
      echo "Missing $f; run ./scripts/download_bmodel.sh first." >&2
      exit 2
    fi
  done
  model_args+=(--backbone "$work/$backbone" --decoder "$work/$decoder" --config "$work/$config")
fi
# CV186X cannot hold backbone and pixel decoder in the NPU heap at once.
if [[ "$chip" == "CV186X" && "$model" == "2b" ]]; then
  model_args+=(--sequential)
fi
image=datasets/parasol.png
output=${WEVIS_OUTPUT:-board-results}
for task in referring matting; do
  python3 "$sample/python/inference.py" "${model_args[@]}" \
    --image "$image" --task "$task" --query "the red umbrella in the lower center" \
    --device "$device" --warmup 1 --repeat 3 --output "$output/$task"
done
