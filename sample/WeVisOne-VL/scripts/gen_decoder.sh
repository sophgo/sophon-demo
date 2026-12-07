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
quant=${3:-F16}
sample=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$output"
cd "$output"
python3 "$sample/tools/export_decoder.py" "$weights" mask.onnx
model_transform.py --debug --model_name wevis_mask --model_def mask.onnx --mlir mask.mlir
model_deploy.py --mlir mask.mlir --chip bm1684x2 --quantize "$quant" --num_core 1 --model mask.bmodel
model_tool --info mask.bmodel
sha256sum mask.bmodel
