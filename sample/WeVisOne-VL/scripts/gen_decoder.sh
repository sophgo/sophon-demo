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
weights=$(realpath "${1:?provide the weights directory}")
output=$(realpath -m "${2:?provide the build directory}")
chip=${3:-cv84x6}
quant=${4:-}
sample=$(cd "$(dirname "$0")/.." && pwd)

# Chip-specific pixel decoder defaults:
#  - bm1684x: F16 decoder produces NaN on board, use BF16
#  - bm1688: --opt 1 matches the published decoders and reduces device memory
#  - cv186x: --opt 1 keeps the decoder within the 768 MB NPU heap
case "$chip" in
  cv84x6|bm1684x2) chip=cv84x6; quant=${quant:-F16}; extra=() ;;
  bm1684x) quant=${quant:-BF16}; extra=() ;;
  bm1688) quant=${quant:-F16}; extra=(--opt 1) ;;
  cv186x) quant=${quant:-F16}; extra=(--opt 1) ;;
  *) echo "unsupported chip: $chip (cv84x6|bm1684x|bm1688|cv186x)" >&2; exit 2 ;;
esac

mkdir -p "$output"
cd "$output"
python3 "$sample/tools/export_decoder.py" "$weights" mask.onnx
model_transform.py --debug --model_name wevis_mask --model_def mask.onnx --mlir mask.mlir
model_deploy.py --mlir mask.mlir --chip "$chip" --quantize "$quant" --num_core 1 "${extra[@]}" --model mask.bmodel
model_tool --info mask.bmodel
sha256sum mask.bmodel
