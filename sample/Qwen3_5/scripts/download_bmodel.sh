#!/bin/bash
pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade
scripts_dir=$(dirname $(readlink -f "$0"))

pushd $scripts_dir

function download_datasets {
    if [ ! -d "../datasets" ]; then
        python3 -m dfss --url=open@sophgo.com:sophon-demo/Qwen3_5/datasets.zip
        unzip datasets.zip -d ..
        rm datasets.zip
    fi
    pushd ../python
    if [ ! -d "config" ]; then
        python3 -m dfss --url=open@sophgo.com:sophon-demo/Qwen3_5/config.zip
        unzip config.zip -d .
        rm config.zip
    fi
    popd
}

function download_bm1684x_2b {
    if [ ! -d "../models/BM1684X" ]; then
        mkdir -p ../models/BM1684X
    fi
    pushd ../models/BM1684X
        python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-2b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260415_111517.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-2b-int4-autoround_w4bf16_seq8192_bm1684x_1dev_history_dynamic_20260722_164018.bmodel
    popd
}

function download_bm1684x_4b {
    if [ ! -d "../models/BM1684X" ]; then
        mkdir -p ../models/BM1684X
    fi
    pushd ../models/BM1684X
        python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-4b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260416_144422.bmodel
    popd
}

function download_bm1684x_9b {
    if [ ! -d "../models/BM1684X" ]; then
        mkdir -p ../models/BM1684X
    fi
    pushd ../models/BM1684X
        python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-9b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260416_150658.bmodel
    popd
}

function download_bm1688 {
    if [ ! -d "../models/BM1688" ]; then
        mkdir -p ../models/BM1688
    fi
    pushd ../models/BM1688
        python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-2b-int4-autoround_w4bf16_seq2048_bm1688_2core_dynamic_20260415_212627.bmodel
        python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-4b-int4-autoround_w4bf16_seq2048_bm1688_2core_dynamic_20260416_145112.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-2b-int4-autoround_w4bf16_seq8192_bm1688_2core_history_dynamic_20260722_160000.bmodel
    popd
}

function download_cv84x6_08b {
    if [ ! -d "../models/CV84X6" ]; then
        mkdir -p ../models/CV84X6
    fi
    pushd ../models/CV84X6
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_1core_dynamic_20261029_204708.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261103_163740.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_3core_dynamic_20261103_164012.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261029_204926.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-0.8b-int4-autoround_w4bf16_seq8192_cv84x6_4core_history_dynamic_20261029_205126.bmodel
    popd
}

function download_cv84x6_2b {
    if [ ! -d "../models/CV84X6" ]; then
        mkdir -p ../models/CV84X6
    fi
    pushd ../models/CV84X6
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_1dev_dynamic.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261104_201122.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_3core_dynamic_20261104_201944.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20260914_220350.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-2b-int4-autoround_w4bf16_seq8192_cv84x6_4core_history_dynamic_20260914_162017.bmodel
    popd
}

function download_cv84x6_4b {
    if [ ! -d "../models/CV84X6" ]; then
        mkdir -p ../models/CV84X6
    fi
    pushd ../models/CV84X6
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_1dev_dynamic.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261104_203244.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20260914_220525.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20260914_155714.bmodel
    popd
}

function download_cv84x6_9b {
    if [ ! -d "../models/CV84X6" ]; then
        mkdir -p ../models/CV84X6
    fi
    pushd ../models/CV84X6
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_1core_dynamic_20260914_220006.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261105_105915.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20260914_152921.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20260914_154012.bmodel
    popd
}

function download_cv84x6_35b {
    if [ ! -d "../models/CV84X6" ]; then
        mkdir -p ../models/CV84X6
    fi
    pushd ../models/CV84X6
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-35b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20260917_182047.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-35b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20260918_122058.bmodel
    popd
}

function download_cv84x6_35b_3.6 {
    if [ ! -d "../models/CV84X6" ]; then
        mkdir -p ../models/CV84X6
    fi
    pushd ../models/CV84X6
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20260924_162342.bmodel
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20260924_165230.bmodel
    popd
}

function download_cv84x6_35b_3.6_128k {
    if [ ! -d "../models/CV84X6" ]; then
        mkdir -p ../models/CV84X6
    fi
    pushd ../models/CV84X6
        python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq131072_cv84x6_4core_history_dynamic_20261211_144754.bmodel
    popd
}

if [ "$1" == "bm1684x_2b" ]; then
    download_datasets
    download_bm1684x_2b
elif [ "$1" == "bm1684x_4b" ]; then
    download_datasets
    download_bm1684x_4b
elif [ "$1" == "bm1684x_9b" ]; then
    download_datasets
    download_bm1684x_9b
elif [ "$1" == "bm1688" ]; then
    download_datasets
    download_bm1688
elif [ "$1" == "cv84x6_08b" ]; then
    download_datasets
    download_cv84x6_08b
elif [ "$1" == "cv84x6_2b" ]; then
    download_datasets
    download_cv84x6_2b
elif [ "$1" == "cv84x6_4b" ]; then
    download_datasets
    download_cv84x6_4b
elif [ "$1" == "cv84x6_9b" ]; then
    download_datasets
    download_cv84x6_9b
elif [ "$1" == "cv84x6_35b" ]; then
    download_datasets
    download_cv84x6_35b
elif [ "$1" == "cv84x6_35b_3.6" ]; then
    download_datasets
    download_cv84x6_35b_3.6
elif [ "$1" == "cv84x6_35b_3.6_128k" ]; then
    download_datasets
    download_cv84x6_35b_3.6_128k
elif [ "$1" == "all" ]; then
    download_datasets
    download_bm1684x_2b
    download_bm1684x_4b
    download_bm1684x_9b
    download_bm1688
    download_cv84x6_08b
    download_cv84x6_2b
    download_cv84x6_4b
    download_cv84x6_9b
    download_cv84x6_35b
else
    echo "Error Parameter"
    echo "Usage: $0 [all|bm1684x_2b|bm1684x_4b|bm1684x_9b|bm1688|cv84x6_08b|cv84x6_2b|cv84x6_4b|cv84x6_9b|cv84x6_35b|cv84x6_35b_3.6|cv84x6_35b_3.6_128k]"
    exit 1
fi