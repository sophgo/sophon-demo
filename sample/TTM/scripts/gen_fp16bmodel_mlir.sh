#!/bin/bash
#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#
# Compile the TTM R3 split graph (forecasters only) to an FP16 BModel.
# The split graph keeps the numerically ill-conditioned LOWESS/scaler on the
# host, so plain FP16 needs no quantization table.
#
# Usage: ./gen_fp16bmodel_mlir.sh [target]
#   target: cv186x (default) | bm1688 | bm1684x
#
# Input : ../models/onnx/ttm_r3_tpu.onnx
# Output: ../models/<TARGET>/ttm_r3_<target>_fp16_1b.bmodel

set -e

model_dir=$(dirname $(readlink -f "$0"))
pushd $model_dir > /dev/null
name=ttm_r3
out_name=ttm_r3

if [ -z "$1" ]; then
    target=cv186x
else
    target=${1,,}
fi
target_dir=${target^^}

outdir=../models/$target_dir
onnx=../models/onnx/${name}_tpu.onnx

if [ ! -f "$onnx" ]; then
    echo "missing $onnx"
    echo "run tools/export_onnx.py --split followed by tools/prepare_tpu_onnx.py --split first"
    exit 1
fi

function gen_mlir()
{
    model_transform.py \
        --model_name $name \
        --model_def $onnx \
        --input_shapes "[[1,512,1],[1,90,1]]" \
        --output_names trend_quantile,resid_quantile \
        --mlir ${name}.mlir || exit 1
}

function gen_fp16bmodel()
{
    model_deploy.py \
        --mlir ${name}.mlir \
        --quantize F16 \
        --chip $target \
        --model ${out_name}_${target}_fp16_1b.bmodel || exit 1
    mv ${out_name}_${target}_fp16_1b.bmodel $outdir
}

mkdir -p $outdir

gen_mlir
gen_fp16bmodel

popd > /dev/null
