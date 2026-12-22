#!/bin/bash
model_dir=$(dirname $(readlink -f "$0"))

if [ ! $1 ]; then
    target=bm1684x
    target_dir=BM1684X
else
    target=${1,,}
    target_dir=${target^^}
    if test $target = "bm1684x2"; then
        target_dir=CV84X6
    fi
fi

outdir=../models/$target_dir

function gen_mlir()
{
    model_transform.py \
        --model_name resnet50_$1b \
        --model_def ../models/torch/resnet50-11ad3fa6.torchscript.pt \
        --input_shapes [[$1,3,224,224]] \
        --mean 103.53,116.28,123.67 \
        --scale 0.01742919,0.017507,0.01712475 \
        --pixel_format rgb  \
        --test_input ../datasets/cali_data/ILSVRC2012_val_00000555.jpg \
        --test_result resnet50_$1b_top_outputs.npz \
        --mlir resnet50_$1b.mlir \
	    --onnx_sim="skip_fuse_bn"
    cp -r resnet50_$1b.mlir torch.mlir
}

function gen_mlir_onnx()
{
    model_transform.py \
        --model_name resnet50_$1b \
        --model_def ../models/onnx/resnet_dynamic.onnx \
        --input_shapes [[$1,3,224,224]] \
        --mean 103.53,116.28,123.67 \
        --scale 0.01742919,0.017507,0.01712475 \
        --pixel_format rgb  \
        --test_input ../datasets/cali_data/ILSVRC2012_val_00000555.jpg \
        --test_result resnet50_$1b_top_outputs.npz \
        --mlir resnet50_$1b.mlir \
        --onnx_sim="skip_fuse_bn"
    cp -r resnet50_$1b.mlir onnx.mlir
}

function gen_cali_table()
{
    run_calibration.py resnet50_$1b.mlir \
        --dataset ../datasets/cali_data \
        --input_num 200 \
        -o resnet50_cali_table
}

function gen_int8bmodel()
{
    model_deploy.py \
        --mlir resnet50_$1b.mlir \
        --quantize INT8 \
        --chip $target \
        --calibration_table resnet50_cali_table \
        --model resnet50_int8_$1b.bmodel \
        --test_input resnet50_$1b_in_f32.npz \
        --test_reference resnet50_$1b_top_outputs.npz
        #--debug

    mv resnet50_int8_$1b.bmodel $outdir/
    if test $target = "bm1688";then
        model_deploy.py \
            --mlir resnet50_$1b.mlir \
            --quantize INT8 \
            --chip $target \
            --model resnet50_int8_$1b_2core.bmodel \
            --calibration_table resnet50_cali_table \
            --test_input resnet50_$1b_in_f32.npz \
            --test_reference resnet50_$1b_top_outputs.npz \
            --num_core 2
        mv resnet50_int8_$1b_2core.bmodel $outdir/
    fi
    if { test $target = "bm1684x2" -o $target = "cv84x6"; } && test $1 -eq 4; then
        model_deploy.py \
            --mlir resnet50_$1b.mlir \
            --quantize INT8 \
            --chip $target \
            --model resnet50_int8_$1b_4core.bmodel \
            --calibration_table resnet50_cali_table \
            --test_input resnet50_$1b_in_f32.npz \
            --test_reference resnet50_$1b_top_outputs.npz \
            --num_core 4
        mv resnet50_int8_$1b_4core.bmodel $outdir/
    fi
}

pushd $model_dir
if [ ! -d $outdir ]; then
    mkdir -p $outdir
fi
# batch_size=1
#gen_mlir 1
gen_mlir_onnx 1
gen_cali_table 1
gen_int8bmodel 1

# batch_size=4
gen_mlir_onnx 4
#gen_cali_table 4
gen_int8bmodel 4

popd
