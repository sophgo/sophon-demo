#!/usr/bin/env bash
#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

# Compile PP-YOLOE-M INT8 (1-core, uint8 RGB_PLANAR fused /255) for CV84X6
# strictly using official GitHub sophgo/tpu-mlir (v1.31).
set -euo pipefail
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
  cat <<EOF
Usage: $0 [ONNX [CALI_TABLE [OUT_DIR]]]
Compile PP-YOLOE-M INT8 for CV84X6 (BATCHES defaults to "8 1").
Set CALI_DATASET to an image directory to recalibrate each batch instead
of using CALI_TABLE (default: scripts/cali/ppyoloe_m.cali).
EOF
  exit 0
fi
export BMRT_CORE_FIXED_NEURON=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CHIP="${CHIP:-cv84x6}"
NUM_CORE="${NUM_CORE:-1}"
ONNX_PATH="${1:-${ONNX_PATH:-${SCRIPT_DIR}/../models/onnx/ppyoloe_m.onnx}}"
CALI_TABLE="${2:-${CALI_TABLE:-${SCRIPT_DIR}/cali/ppyoloe_m.cali}}"
OUT_DIR="${3:-${OUT_DIR:-${SCRIPT_DIR}/../models/CV84X6}}"
BATCHES="${BATCHES:-8 1}"
WORK_ROOT="${WORK_ROOT:-${TMPDIR:-/tmp}}"

SCALE_1_255="0.00392156862745098,0.00392156862745098,0.00392156862745098"

if [[ ! -f "${ONNX_PATH}" ]]; then
  echo "ERROR: ONNX file not found: ${ONNX_PATH}" >&2
  exit 1
fi
if [[ -n "${CALI_DATASET:-}" ]]; then
  if [[ ! -d "${CALI_DATASET}" ]]; then
    echo "ERROR: Calibration directory not found: ${CALI_DATASET}" >&2
    exit 1
  fi
  CALI_DATASET="$(realpath "${CALI_DATASET}")"
elif [[ ! -f "${CALI_TABLE}" ]]; then
  echo "ERROR: Calibration table not found: ${CALI_TABLE}" >&2
  exit 1
else
  CALI_TABLE="$(realpath "${CALI_TABLE}")"
fi

mkdir -p "${OUT_DIR}" "${WORK_ROOT}"
OUT_DIR="$(realpath "${OUT_DIR}")"
WORK_ROOT="$(mktemp -d "$(realpath "${WORK_ROOT}")/refine.XXXXXXXX")"
# Only remove the private temporary child, never the caller's scratch root.
cleanup() {
  rm -rf -- "${WORK_ROOT}"
}
trap cleanup EXIT

echo "=== TPU-MLIR version ==="
(cd "${WORK_ROOT}" && model_tool --version)

ONNX_PATH="$(realpath "${ONNX_PATH}")"
for b in ${BATCHES}; do
  [[ "${b}" == 8 || "${b}" == 1 ]] || exit 2
  tag="ppyoloe_m_int8_1core_b${b}_u8in"
  bdir="${WORK_ROOT}/${tag}"
  mkdir -p "${bdir}"
  pushd "${bdir}" >/dev/null

  echo "=== Compiling ${tag} (chip=${CHIP}, num_core=${NUM_CORE}, batch=${b}) ==="
  model_transform.py \
    --model_name "${tag}" \
    --model_def "${ONNX_PATH}" \
    --input_shapes "[[${b},3,640,640]]" \
    --mean 0.0,0.0,0.0 \
    --scale "${SCALE_1_255}" \
    --pixel_format rgb \
    --channel_format nchw \
    --mlir "${tag}.mlir"

  # Use the transformed graph's RGB scaling for image calibration.
  # Keep the generated table private to this batch and leave the preset intact.
  if [[ -n "${CALI_DATASET:-}" ]]; then
    CALI_TABLE="${bdir}/${tag}.cali"
    run_calibration.py "${tag}.mlir" --dataset "${CALI_DATASET}" \
      --input_num 200 -o "${CALI_TABLE}"
  fi

  model_deploy.py \
    --mlir "${tag}.mlir" \
    --chip "${CHIP}" \
    --num_core "${NUM_CORE}" \
    --quantize INT8 \
    --calibration_table "${CALI_TABLE}" \
    --fuse_preprocess \
    --customization_format RGB_PLANAR \
    --model "${tag}.bmodel"

  cp "${tag}.bmodel" "${OUT_DIR}/${tag}.bmodel"
  model_tool --info "${OUT_DIR}/${tag}.bmodel" > "${OUT_DIR}/model_tool_info_${tag}.txt"

  # Explicitly remove intermediate artifacts (.mlir/.npz/.profile/.json)
  popd >/dev/null
  rm -rf -- "${bdir}"
done

ls -lh "${OUT_DIR}"/ppyoloe_m_int8_1core_*_u8in.bmodel
