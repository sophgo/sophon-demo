#!/bin/bash
model_dir=$(dirname $(readlink -f "$0"))

if [ ! $1 ]; then
    target=bm1684x
    target_dir=BM1684X
else
    target=${1,,}
    target_dir=${target^^}
    if test $target = "bm1684"
    then
        echo "bm1684 do not support fp16"
        exit
    fi
fi

outdir=../models/$target_dir

gen_mlir()
{
    model_transform.py \
        --model_name groundingdino \
        --model_def ../models/onnx/GroundingDino.onnx \
        --input_shapes [[1,3,800,800],[1,256],[1,256,256],[1,256],[1,256],[1,256,256],[1,256],[1,13294,4]]  \
        --mlir groundingdino.mlir
}

gen_fp16bmodel()
{
    model_deploy.py \
        --mlir groundingdino.mlir \
        --quantize F16 \
        --chip ${target} \
        --model groundingdino_${target}_fp16.bmodel

    mv groundingdino_${target}_fp16.bmodel $outdir/
}

# CV84X6: tpu.TopK(use_hau=true) 会被 SubnetDivide 强制切进 TPU_DYNAMIC(HAU) 子网，
# 当前固件跑该路径会挂死 TPU（bmrt_test 卡住、driver wait api timeout）。
# 这里在 stage-1 产物上把 use_hau 改成 false（走静态多核路径），再用 TPU-MLIR 自带的
# mlir_to_model 跑完 stage-2 + codegen（与 model_deploy.py 的后半段相同）。
# 需要 TPU-MLIR 1.30 及以上版本。
gen_fp16bmodel_cv84x6()
{
    # --not_gen_bmodel: 只做 lowering，保留 *_tpu.mlir 和 *_tpu_weights.npz
    model_deploy.py \
        --mlir groundingdino.mlir \
        --quantize F16 \
        --chip cv84x6 \
        --tolerance 0.95,0.89 \
        --not_gen_bmodel \
        --model groundingdino_cv84x6_f16.bmodel

    # 将 TopK 的 use_hau 置 false（loc "/transformer/TopK"）
    sed -i 's/\(tpu\.TopK.*\)use_hau = true/\1use_hau = false/' groundingdino_cv84x6_f16_tpu.mlir

    python3 - <<'PY'
from tpu_mlir.python.utils.mlir_shell import mlir_to_model

mlir_to_model(
    tpu_mlir="groundingdino_cv84x6_f16_tpu.mlir",
    bmodel_path="groundingdino_cv84x6_fp16.bmodel",
    final_mlir="groundingdino_cv84x6_fp16_final.mlir",
    dynamic=False,
    opt=2,
    group_by_cores="auto",
    compress_mode="none",
    model_version="latest",
    gdma_check=False,
    layer_group_cache="groundingdino_cv84x6_f16.layer_group_cache.json",
    command_mem={},
)
PY

    mv groundingdino_cv84x6_fp16.bmodel $outdir/
}

pushd $model_dir
if [ ! -d $outdir ]; then
    mkdir -p $outdir
fi

# batch size 1
if test $target = "cv84x6"; then
    gen_mlir 1
    gen_fp16bmodel_cv84x6 1
else
    gen_mlir 1
    gen_fp16bmodel 1
fi

popd
